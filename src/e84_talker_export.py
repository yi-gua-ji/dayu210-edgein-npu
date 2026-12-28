"""E8.4: export Talker Linear projections as per-op RKNN FP16 subgraphs + CPU weights.

Mirrors the Thinker e4b split: big GEMMs on NPU, stateful/elementwise ops on CPU.
Run on chunge: python3 src/e84_talker_export.py
"""
import sys, json, os, time
import numpy as np
import torch
from safetensors.torch import load_file
from rknn.api import RKNN

ROOT = "/home/ycg/edgein"
OUT = ROOT + "/e84_talker"
os.makedirs(OUT, exist_ok=True)
cfg = json.load(open(ROOT + "/bf16/config.json"))
stored = load_file(ROOT + "/bf16/model-duplex.safetensors")
tw_all = {k[len("talker."):]: v for k, v in stored.items() if k.startswith("talker.")}
sc = {k[:-len(".int8_scale")]: v.float() for k, v in tw_all.items() if k.endswith(".int8_scale")}
tw = {}
for k, v in tw_all.items():
    if k.endswith(".int8_scale"):
        continue
    tw[k] = (v.float() * sc[k].reshape(-1, *([1] * (v.ndim - 1)))).to(torch.float32) if k in sc else v.float()

# Discover every 2D Linear weight (out, in) and its optional bias
linears = []
for k, v in tw.items():
    if k.endswith(".weight") and v.ndim == 2 and not k.endswith(".int8_scale"):
        bk = k[:-len(".weight")] + ".bias"
        linears.append((k, v, tw.get(bk)))
linears.sort()
print(f"E84 EXPORT {len(linears)} linear projections, {len(tw)} tensors, {len(sc)} scales", flush=True)

# CPU-side weights: norms, embeddings, prefix/bos
lin_keys = {k for k, _, _ in linears}
cpu_keys = [k for k in tw if k not in lin_keys and not k.endswith(".bias")]
cpu_keys += [k for k in tw if k.startswith("codec_history_embeddings.") and k.endswith(".weight")]
for k in cpu_keys:
    tw[k].numpy().tofile(f"{OUT}/w_{k.replace('.', '_')}.bin")
for k, _, b in linears:
    if b is not None:
        b.numpy().tofile(f"{OUT}/b_{k.replace('.', '_')}.bin")
print(f"E84 CPU WEIGHTS {len(cpu_keys)}", flush=True)

def export_one(name, W, B):
    onnx_p = f"{OUT}/{name}.onnx"
    rknn_p = f"{OUT}/{name}.rknn"
    in_f, out_f = W.shape[1], W.shape[0]
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(in_f, out_f, bias=B is not None)
            with torch.no_grad():
                self.lin.weight.copy_(W)
                if B is not None: self.lin.bias.copy_(B)
        def forward(self, x):
            return self.lin(x)
    m = M().eval()
    torch.onnx.export(m, (torch.zeros(1, in_f),), onnx_p, opset_version=17,
                      do_constant_folding=True, dynamo=False,
                      input_names=["x"], output_names=["y"])
    r = RKNN(verbose=False)
    r.config(target_platform="rk3588", float_dtype="float16")
    assert r.load_onnx(onnx_p) == 0, f"load {name}"
    assert r.build(do_quantization=False) == 0, f"build {name}"
    r.export_rknn(rknn_p)
    r.release()
    os.remove(onnx_p)
    return os.path.getsize(rknn_p)

t0 = time.perf_counter()
total = 0
for idx, (k, W, B) in enumerate(linears):
    name = "T_" + k.replace(".", "_").replace("_weight", "")
    sz = export_one(name, W, B)
    total += sz
    if (idx + 1) % 20 == 0 or idx == len(linears) - 1:
        print(f"E84 PROGRESS {idx+1}/{len(linears)} {name} {sz/1e6:.2f}MB "
              f"elapsed={time.perf_counter()-t0:.1f}s", flush=True)
print(f"E84 DONE {len(linears)} rknn total={total/1e6:.1f}MB time={time.perf_counter()-t0:.1f}s", flush=True)
