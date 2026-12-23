"""E2b: W8A8 quantization of layer-0 GEMM subgraphs with real activation calibration.

Also saves full PyTorch reference output vectors for board-side cosine validation.
"""
import os
import numpy as np
import torch
import onnx
from safetensors import safe_open
from rknn.api import RKNN

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
OUT = "/home/ycg/edgein/e2-runtime-w8a8"
os.makedirs(OUT, exist_ok=True)
P = "thinker.model.language_model.layers.0."
M = 64

with safe_open(BF16, framework="pt", device="cpu") as f:
    W = {k: f.get_tensor(k).float() for k in f.keys() if k.startswith(P) and k.endswith(".weight")}
    embed = f.get_tensor("thinker.model.language_model.embed_tokens.weight").float()

def lin(name, inp):
    return torch.nn.functional.linear(inp, W[P + name])

# 8 real calibration sequences of 64 token embeddings each
cal_x, cal_act = [], []
for s in range(8):
    x = embed[100 + s * 64:100 + (s + 1) * 64]
    gate = lin("mlp.gate_proj.weight", x)
    up = lin("mlp.up_proj.weight", x)
    act = torch.nn.functional.silu(gate) * up
    cal_x.append(x.numpy())
    cal_act.append(act.numpy())

# reference outputs for cosine check (seq 0)
x0 = torch.from_numpy(cal_x[0])
ref = {
    "attn_in_a": lin("linear_attn.in_proj_a.weight", x0).numpy(),
    "attn_in_b": lin("linear_attn.in_proj_b.weight", x0).numpy(),
    "attn_in_qkv": lin("linear_attn.in_proj_qkv.weight", x0).numpy(),
    "attn_in_z": lin("linear_attn.in_proj_z.weight", x0).numpy(),
    "mlp_up_gate": lin("mlp.gate_proj.weight", x0).numpy(),
    "mlp_up_up": lin("mlp.up_proj.weight", x0).numpy(),
    "mlp_down": lin("mlp.down_proj.weight", torch.from_numpy(cal_act[0])).numpy(),
    "attn_out": lin("linear_attn.out_proj.weight", x0).numpy(),
}
for k, v in ref.items():
    np.save(f"{OUT}/ref_{k}.npy", v.astype(np.float32))
np.save(f"{OUT}/e2_ref_x.npy", cal_x[0].astype(np.float32))

def save_cal(tag, arrs, in_dim):
    d = f"{OUT}/cal_{tag}"
    os.makedirs(d, exist_ok=True)
    lines = []
    for i, a in enumerate(arrs):
        p = f"{d}/c{i}.npy"
        np.save(p, a.astype(np.float32))
        lines.append(p)
    txt = f"{d}/dataset.txt"
    open(txt, "w").write("\n".join(lines) + "\n")
    return txt

def export_onnx(name, weights, in_dim):
    X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [M, in_dim])
    outs = [onnx.helper.make_tensor_value_info(f"Y{i}", onnx.TensorProto.FLOAT, [M, w.shape[0]])
            for i, w in enumerate(weights)]
    nodes, inits = [], []
    for i, w in enumerate(weights):
        nodes.append(onnx.helper.make_node("MatMul", ["X", f"W{i}"], [f"Y{i}"]))
        inits.append(onnx.numpy_helper.from_array(np.ascontiguousarray(w.T.numpy()), name=f"W{i}"))
    g = onnx.helper.make_graph(nodes, name, [X], outs, inits)
    m = onnx.helper.make_model(g, opset_imports=[onnx.helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    path = f"{OUT}/{name}.onnx"
    onnx.save(m, path)
    return path

specs = [
    ("e2_attn_in", [W[P + "linear_attn.in_proj_a.weight"], W[P + "linear_attn.in_proj_b.weight"],
                    W[P + "linear_attn.in_proj_qkv.weight"], W[P + "linear_attn.in_proj_z.weight"]], 2048, cal_x),
    ("e2_mlp_up", [W[P + "mlp.gate_proj.weight"], W[P + "mlp.up_proj.weight"]], 2048, cal_x),
    ("e2_mlp_down", [W[P + "mlp.down_proj.weight"]], 6144, cal_act),
    ("e2_attn_out", [W[P + "linear_attn.out_proj.weight"]], 2048, cal_x),
]
for name, weights, in_dim, cal in specs:
    p = export_onnx(name, weights, in_dim)
    cal_txt = save_cal(name, cal, in_dim)
    rknn = RKNN(verbose=False)
    rknn.config(target_platform="rk3588", quantized_dtype="w8a8", quantized_algorithm="normal")
    assert rknn.load_onnx(p) == 0, p
    ret = rknn.build(do_quantization=True, dataset=cal_txt)
    assert ret == 0, (name, ret)
    out = f"{OUT}/{name}_w8a8.rknn"
    rknn.export_rknn(out)
    print("EXPORT", os.path.basename(out), f"{os.path.getsize(out)/1e6:.1f}MB", flush=True)
    rknn.release()
print("E2B-EXPORT-DONE", flush=True)
