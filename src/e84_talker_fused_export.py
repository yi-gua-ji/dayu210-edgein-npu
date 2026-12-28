"""E8.6b: export fused Talker Linear projections as M=1 FP16 RKNN subgraphs.

Mathematically identical to e84_talker_export.py, but merges same-input GEMMs:
  q_proj + k_proj + v_proj      -> qkv (4096 out)
  mlp.gate_proj + mlp.up_proj   -> gate_up (2*ffn out)
  residual_predictor.heads_0..14 -> res_heads (15*2048 out)
Run on chunge: python3 src/e84_talker_fused_export.py
"""
import os, time
import torch
from safetensors.torch import load_file
from rknn.api import RKNN

ROOT = "/home/ycg/edgein"
OUT = ROOT + "/e84_talker_fused"
os.makedirs(OUT, exist_ok=True)
stored = load_file(ROOT + "/bf16/model-duplex.safetensors")
tw_all = {k[len("talker."):]: v for k, v in stored.items() if k.startswith("talker.")}
sc = {k[:-len(".int8_scale")]: v.float() for k, v in tw_all.items() if k.endswith(".int8_scale")}

def deq(k):
    v = tw_all[k].float()
    if k in sc:
        v = v * sc[k].reshape(-1, *([1] * (v.ndim - 1)))
    return v

def export_one(name, W):
    onnx_p = f"{OUT}/{name}.onnx"
    rknn_p = f"{OUT}/{name}.rknn"
    in_f, out_f = W.shape[1], W.shape[0]
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(in_f, out_f, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(W)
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

specs = []
for pfx, nl, ffn in [("backbone.layers", 12, 3072), ("residual_predictor.backbone.layers", 2, 1664)]:
    for l in range(nl):
        p = f"{pfx}.{l}."
        tag = "F_backbone" if l < 12 and pfx.startswith("backbone") else "F_rp"
        specs.append((f"{tag}_L{l:02d}_qkv", torch.cat([
            deq(p + "self_attn.q_proj.weight"), deq(p + "self_attn.k_proj.weight"),
            deq(p + "self_attn.v_proj.weight")], dim=0)))
        specs.append((f"{tag}_L{l:02d}_gate_up", torch.cat([
            deq(p + "mlp.gate_proj.weight"), deq(p + "mlp.up_proj.weight")], dim=0)))
specs.append(("F_res_heads", torch.cat([
    deq(f"residual_predictor.heads.{i}.weight") for i in range(15)], dim=0)))

t0 = time.perf_counter()
total = 0
for i, (name, W) in enumerate(specs):
    sz = export_one(name, W)
    total += sz
    print(f"E86B {i+1}/{len(specs)} {name} out={W.shape[0]} {sz/1e6:.2f}MB elapsed={time.perf_counter()-t0:.1f}s", flush=True)
print(f"E86B DONE {len(specs)} rknn total={total/1e6:.1f}MB time={time.perf_counter()-t0:.1f}s", flush=True)
