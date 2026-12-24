"""E4b-M: export layer-0 (linear) & layer-3 (full) W8A8 subgraphs at M=128/256
for NPU batch-throughput probing. Calibration rows are built by concatenating
existing M=64 real activation samples (2x / 4x).
"""
import os, sys, json
import numpy as np
import onnx
from safetensors import safe_open
from rknn.api import RKNN

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
BASE = "/home/ycg/edgein/e4b-runtime"
OUT = "/home/ycg/edgein/e4b-mbench"
PREFIX = "thinker.model.language_model."
os.makedirs(OUT, exist_ok=True)


def export(name, weights, in_dim, cal_tag, m):
    X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [m, in_dim])
    outs = [onnx.helper.make_tensor_value_info(f"Y{i}", onnx.TensorProto.FLOAT, [m, w.shape[0]])
            for i, w in enumerate(weights)]
    nodes, inits = [], []
    for i, w in enumerate(weights):
        nodes.append(onnx.helper.make_node("MatMul", ["X", f"W{i}"], [f"Y{i}"]))
        inits.append(onnx.numpy_helper.from_array(np.ascontiguousarray(w.numpy().T), name=f"W{i}"))
    g = onnx.helper.make_graph(nodes, name, [X], outs, inits)
    mod = onnx.helper.make_model(g, opset_imports=[onnx.helper.make_opsetid("", 17)])
    mod.ir_version = 8
    onnx.checker.check_model(mod)
    p = f"{OUT}/{name}.onnx"; onnx.save(mod, p)
    d = f"{OUT}/cal_{name}"; os.makedirs(d, exist_ok=True)
    src = f"{BASE}/cal_{cal_tag}/dataset.txt"
    files = open(src).read().split()
    rep = m // 64
    lines = []
    for i in range(4):
        arr = np.concatenate([np.load(files[(i * rep + j) % len(files)]) for j in range(rep)], axis=0)
        assert arr.shape[0] == m
        fp = f"{d}/c{i}.npy"; np.save(fp, arr.astype(np.float32)); lines.append(fp)
    txt = f"{d}/dataset.txt"; open(txt, "w").write("\n".join(lines) + "\n")
    rknn = RKNN(verbose=False)
    rknn.config(target_platform="rk3588", quantized_dtype="w8a8", quantized_algorithm="normal")
    assert rknn.load_onnx(p) == 0
    assert rknn.build(do_quantization=True, dataset=txt) == 0
    out = f"{OUT}/{name}_w8a8.rknn"
    rknn.export_rknn(out); rknn.release()
    os.remove(p)
    print(f"EXPORT {name} m={m} {os.path.getsize(out)/1e6:.1f}MB", flush=True)


with safe_open(BF16, framework="pt", device="cpu") as f:
    for m in (128, 256):
        for li, kind in ((0, "linear"), (3, "full")):
            p = f"{PREFIX}layers.{li}."
            if kind == "linear":
                l = p + "linear_attn."
                w_qkv = [f.get_tensor(l + k).float() for k in
                         ["in_proj_a.weight", "in_proj_b.weight", "in_proj_qkv.weight", "in_proj_z.weight"]]
                w_o = [f.get_tensor(l + "out_proj.weight").float()]
                cal = {"qkv": f"L{li:02d}_qkv", "o": f"L{li:02d}_o"}
            else:
                a = p + "self_attn."
                w_qkv = [f.get_tensor(a + k).float() for k in ["q_proj.weight", "k_proj.weight", "v_proj.weight"]]
                w_o = [f.get_tensor(a + "o_proj.weight").float()]
                cal = {"qkv": f"L{li:02d}_qkv", "o": f"L{li:02d}_o"}
            w_up = [f.get_tensor(p + "mlp." + k).float() for k in ["gate_proj.weight", "up_proj.weight"]]
            w_down = [f.get_tensor(p + "mlp.down_proj.weight").float()]
            specs = [("qkv", w_qkv, 2048, cal["qkv"]),
                     ("o", w_o, 2048, cal["o"]),
                     ("mlp_up", w_up, 2048, f"L{li:02d}_mlp_up"),
                     ("mlp_down", w_down, 6144, f"L{li:02d}_mlp_down")]
            for tag, ws, dim, ctag in specs:
                export(f"L{li:02d}_{tag}_m{m}", ws, dim, ctag, m)
print("MBENCH-EXPORT-DONE", flush=True)
