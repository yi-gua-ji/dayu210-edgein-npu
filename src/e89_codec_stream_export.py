"""E8.9: export fixed-N-frame Codec RKNN FP16 subgraphs for exact streaming decode.

The decoder is fully causal: independent N-frame decode matches the first N frames
of an 8-frame decode bit-for-bit (cos 1.000000). Run on chunge:
  E89_FRAMES=1 python3 src/e89_codec_stream_export.py
"""
import sys, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
import onnx
from safetensors.torch import load_file
from rknn.api import RKNN

ROOT = "/home/ycg/edgein"
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/bf16")
from codec_edgeinstant import EdgeInstantCodecDecoder

N = int(os.environ.get("E89_FRAMES", "1"))
HYBRID = os.environ.get("E89_HYBRID", "0") == "1"
ONNX = ROOT + f"/out/edgein_codec_f{N}.onnx"
CLEAN = ONNX.replace(".onnx", "_clean.onnx")
RKNN_P = ROOT + f"/out/edgein_codec_f{N}_{'hybrid' if HYBRID else 'fp16'}.rknn"
cfg = json.load(open(ROOT + "/bf16/config.json"))
stored = load_file(ROOT + "/bf16/model-duplex.safetensors")
cw_all = {k[len("codec."):]: v for k, v in stored.items() if k.startswith("codec.")}
sc = {k[:-len(".int8_scale")]: v.float() for k, v in cw_all.items() if k.endswith(".int8_scale")}
cw = {k: (v.float() * sc[k].reshape(-1, *([1] * (v.ndim - 1)))).to(torch.float32) if k in sc else v.float()
      for k, v in cw_all.items() if not k.endswith(".int8_scale")}
codec = EdgeInstantCodecDecoder(cfg["codec_config"]).eval()
codec.load_state_dict(cw, strict=True)

class FlatRVQ(torch.nn.Module):
    def __init__(self, orig):
        super().__init__()
        layers = [orig.rvq_first.vq.layers[0]] + list(orig.rvq_rest.vq.layers)
        cb = [l._codebook.embedding_sum / l._codebook.cluster_usage.clamp(min=1e-5)[:, None] for l in layers]
        self.register_buffer("cb0", cb[0].contiguous())
        self.register_buffer("cbr", torch.cat(cb[1:], 0).contiguous())
        self.out0, self.outr = orig.rvq_first.output_proj, orig.rvq_rest.output_proj
    def forward(self, codes):
        q0 = F.embedding(codes[:, 0, :], self.cb0)
        g = torch.arange(15, device=codes.device, dtype=codes.dtype).view(1, 15, 1) * 2048
        qr = F.embedding((codes[:, 1:, :] + g).transpose(1, 2), self.cbr).sum(dim=2)
        return self.out0(q0.transpose(1, 2)) + self.outr(qr.transpose(1, 2))

codec.quantizer = FlatRVQ(codec.quantizer).eval()
ref = codec(torch.tensor(np.fromfile(ROOT + "/out/e81_codes.bin", np.int64).reshape(1, -1, 16)[:, :N]))[0].detach().numpy()
ref.tofile(ROOT + f"/out/e89_ref_pcm_f{N}.bin")

class Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, codes_i32): return self.m(codes_i32.to(torch.long))

torch.onnx.export(Wrap(codec).eval(), (torch.zeros(1, N, 16, dtype=torch.int32),), ONNX,
                  opset_version=17, do_constant_folding=True, dynamo=False,
                  input_names=["codes"], output_names=["pcm"])
m = onnx.load(ONNX)
isnan_out = {n.output[0] for n in m.graph.node if n.op_type == "IsNaN"}
remap = {n.output[0]: n.input[2] for n in m.graph.node if n.op_type == "Where" and n.input[0] in isnan_out}
keep = [n for n in m.graph.node if n.output[0] not in (isnan_out | set(remap))]
del m.graph.node[:]
m.graph.node.extend(keep)
for n in m.graph.node: n.input[:] = [remap.get(i, i) for i in n.input]
onnx.save(m, CLEAN)
print(f"E89 ONNX f{N} size={os.path.getsize(CLEAN)/1e6:.1f}MB", flush=True)

r = RKNN(verbose=False)
if HYBRID:
    cal_dir = ROOT + f"/e89_calib_f{N}"
    os.makedirs(cal_dir, exist_ok=True)
    lines = []
    codes_all = np.fromfile(ROOT + "/out/e81_codes.bin", np.int64).reshape(1, -1, 16)
    for i in range(32):
        st = (i * 3) % (codes_all.shape[1] - N - 1)
        p = f"{cal_dir}/codes_{i:02d}.npy"
        np.save(p, codes_all[:, st:st + N].astype(np.int32))
        lines.append(p)
    cal_txt = f"{cal_dir}/dataset.txt"
    open(cal_txt, "w").write("\n".join(lines) + "\n")
    r.config(target_platform="rk3588", quantized_dtype="w8a8", quantized_algorithm="normal",
             quantized_hybrid_level=1, auto_hybrid_cos_thresh=0.995)
    assert r.load_onnx(CLEAN) == 0
    assert r.build(do_quantization=True, dataset=cal_txt) == 0
else:
    r.config(target_platform="rk3588", float_dtype="float16")
    assert r.load_onnx(CLEAN) == 0
    assert r.build(do_quantization=False) == 0
r.export_rknn(RKNN_P)
r.release()
print(f"E89 RKNN f{N} hybrid={HYBRID} size={os.path.getsize(RKNN_P)/1e6:.1f}MB", flush=True)
