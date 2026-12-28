"""E8.3: export EdgeInstantCodecDecoder to ONNX and verify against PyTorch/ORT.

Run on chunge: python3 src/e83_codec_export.py   (E83_FRAMES=8 default)
"""
import sys, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
import onnxruntime as ort
from safetensors.torch import load_file

ROOT = "/home/ycg/edgein"
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/bf16")
from codec_edgeinstant import EdgeInstantCodecDecoder

NFRAMES = int(os.environ.get("E83_FRAMES", "8"))
ONNX = ROOT + "/out/edgein_codec.onnx"
cfg = json.load(open(ROOT + "/bf16/config.json"))
stored = load_file(ROOT + "/bf16/model-duplex.safetensors")
cw_all = {k[len("codec."):]: v for k, v in stored.items() if k.startswith("codec.")}
sc = {k[:-len(".int8_scale")]: v.float() for k, v in cw_all.items() if k.endswith(".int8_scale")}
cw = {}
for k, v in cw_all.items():
    if k.endswith(".int8_scale"):
        continue
    cw[k] = (v.float() * sc[k].reshape(-1, *([1] * (v.ndim - 1)))).to(torch.float32) if k in sc else v.float()
codec = EdgeInstantCodecDecoder(cfg["codec_config"]).eval()
codec.load_state_dict(cw, strict=True)
print(f"E83 LOAD OK codec={len(cw)} dequant={len(sc)} frames={NFRAMES}", flush=True)

class FlatRVQ(torch.nn.Module):
    """Numerically identical RVQ quantizer without 16-way Split (RKNN fold_constant friendly)."""
    def __init__(self, orig):
        super().__init__()
        layers = [orig.rvq_first.vq.layers[0]] + list(orig.rvq_rest.vq.layers)
        cb = []
        for l in layers:
            c = l._codebook
            cb.append(c.embedding_sum / c.cluster_usage.clamp(min=1e-5)[:, None])
        self.register_buffer("cb0", cb[0].contiguous())
        self.register_buffer("cbr", torch.cat(cb[1:], 0).contiguous())
        self.out0 = orig.rvq_first.output_proj
        self.outr = orig.rvq_rest.output_proj
    def forward(self, codes):  # [1, 16, N]
        q0 = F.embedding(codes[:, 0, :], self.cb0)
        g = torch.arange(15, device=codes.device, dtype=codes.dtype).view(1, 15, 1) * 2048
        idx = codes[:, 1:, :] + g
        qr = F.embedding(idx.transpose(1, 2), self.cbr).sum(dim=2)
        return self.out0(q0.transpose(1, 2)) + self.outr(qr.transpose(1, 2))

codes = np.fromfile(ROOT + "/out/e81_codes.bin", np.int64).reshape(1, -1, 16)[:, :NFRAMES]
codes.tofile(ROOT + "/out/e83_codes.bin")
x = torch.tensor(codes, dtype=torch.long)
with torch.no_grad():
    ref_orig = codec(x)[0].numpy()
    codec.quantizer = FlatRVQ(codec.quantizer).eval()
    ref = codec(x)[0].numpy()
rd = np.abs(ref_orig - ref)
rcos = float(ref_orig @ ref / (np.linalg.norm(ref_orig) * np.linalg.norm(ref) + 1e-30))
print(f"E83 FLATRVQ vs ORIG cos={rcos:.8f} maxdiff={rd.max():.6f}", flush=True)
ref.tofile(ROOT + "/out/e83_ref_pcm.bin")
print(f"E83 TORCH pcm={ref.shape} peak={np.abs(ref).max():.5f} rms={np.sqrt((ref*ref).mean()):.5f}", flush=True)

class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, codes_i32):
        return self.m(codes_i32.to(torch.long))

w = Wrap(codec).eval()
xi = x.to(torch.int32)
t0 = time.perf_counter()
torch.onnx.export(w, (xi,), ONNX, opset_version=17, do_constant_folding=True,
                  dynamo=False, input_names=["codes"], output_names=["pcm"])
print(f"E83 ONNX EXPORT {time.perf_counter()-t0:.1f}s {os.path.getsize(ONNX)/1e6:.1f}MB", flush=True)

s = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
got = s.run(["pcm"], {"codes": codes.astype(np.int32)})[0].reshape(-1)
d = np.abs(ref - got)
cos = float(ref @ got / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-30))
print(f"E83 ORT vs TORCH n={len(got)} cos={cos:.8f} maxdiff={d.max():.6f} "
      f"rms_diff={np.sqrt((d*d).mean()):.6f} peak={np.abs(got).max():.5f}", flush=True)

# Strip transformers' IsNaN -> Where(0, softmax) guard: RKNN 2.3.2 has no CPU IsNaN op.
import onnx
m = onnx.load(ONNX)
isnan_out = {n.output[0] for n in m.graph.node if n.op_type == "IsNaN"}
remap = {}
for n in m.graph.node:
    if n.op_type == "Where" and n.input[0] in isnan_out:
        remap[n.output[0]] = n.input[2]
drop = isnan_out | set(remap)
keep = [n for n in m.graph.node if n.output[0] not in (isnan_out | set(remap.keys()))]
del m.graph.node[:]
m.graph.node.extend(keep)
for n in m.graph.node:
    n.input[:] = [remap.get(i, i) for i in n.input]
CLEAN = ONNX.replace(".onnx", "_clean.onnx")
onnx.save(m, CLEAN)
sclean = ort.InferenceSession(CLEAN, providers=["CPUExecutionProvider"])
cgo = sclean.run(["pcm"], {"codes": codes.astype(np.int32)})[0].reshape(-1)
cd = np.abs(ref - cgo)
ccos = float(ref @ cgo / (np.linalg.norm(ref) * np.linalg.norm(cgo) + 1e-30))
print(f"E83 CLEAN stripped={len(drop)} nodes cos={ccos:.8f} maxdiff={cd.max():.6f} "
      f"rms_diff={np.sqrt((cd*cd).mean()):.6f} size={os.path.getsize(CLEAN)/1e6:.1f}MB", flush=True)
