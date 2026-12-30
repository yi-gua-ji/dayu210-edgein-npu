"""E11.2: export short-batch W8A8 Thinker subgraphs (M=16 / M=8).

Reuses the M=64 real-activation calibration arrays, sliced to the first M rows
so quantization scales stay close to the M=64 working point.
Usage: E112_M=16 E112_OUT=/home/ycg/edgein/e4b-runtime-m16 python3 src/e112_export_m16.py
"""
import os, json
import numpy as np
import onnx
from safetensors import safe_open
from rknn.api import RKNN

ROOT = "/home/ycg/edgein"
M = int(os.environ.get("E112_M", "16"))
OUT = os.environ.get("E112_OUT", f"{ROOT}/e4b-runtime-m{M}")
CAL_SRC = f"{ROOT}/e4b-runtime"
BF16 = f"{ROOT}/bf16/model-lm-0.safetensors"
PREFIX = "thinker.model.language_model."
LAYERS = json.load(open(f"{CAL_SRC}/manifest.json"))["layers"]
os.makedirs(OUT, exist_ok=True)


def cal_dataset(tag, layer):
    """Slice M rows from each M=64 calibration npy for this projection."""
    cands = [f"cal_L{layer:02d}_{tag}", f"cal_L{layer:02d}_{tag.replace('mlp_', '')}"]
    src = None
    for c in cands:
        if os.path.isdir(f"{CAL_SRC}/{c}"):
            src = f"{CAL_SRC}/{c}"
            break
    if src is None:
        raise RuntimeError(f"no cal dir for L{layer:02d}_{tag}")
    dst = f"{OUT}/cal_L{layer:02d}_{tag}"
    os.makedirs(dst, exist_ok=True)
    lines = open(f"{src}/dataset.txt").read().splitlines()
    paths = []
    for j, p in enumerate(lines):
        a = np.load(p)
        if a.shape[0] < M:
            continue
        q = f"{dst}/c{j:02d}.npy"
        np.save(q, np.ascontiguousarray(a[:M]))
        paths.append(q)
    ds = f"{dst}/dataset.txt"
    open(ds, "w").write("".join(x + "\n" for x in paths))
    return ds


def export(name, weights, in_dim, dataset):
    X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [M, in_dim])
    outs = [onnx.helper.make_tensor_value_info(f"Y{i}", onnx.TensorProto.FLOAT, [M, w.shape[0]])
            for i, w in enumerate(weights)]
    nodes, inits = [], []
    for i, w in enumerate(weights):
        nodes.append(onnx.helper.make_node("MatMul", ["X", f"W{i}"], [f"Y{i}"]))
        inits.append(onnx.numpy_helper.from_array(np.ascontiguousarray(w.numpy().T), name=f"W{i}"))
    g = onnx.helper.make_graph(nodes, name, [X], outs, inits)
    m = onnx.helper.make_model(g, opset_imports=[onnx.helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    p = f"{OUT}/{name}.onnx"
    onnx.save(m, p)
    rknn = RKNN(verbose=False)
    rknn.config(target_platform="rk3588", quantized_dtype="w8a8", quantized_algorithm="normal")
    assert rknn.load_onnx(p) == 0, f"load_onnx {name}"
    assert rknn.build(do_quantization=True, dataset=dataset) == 0, f"build {name}"
    out = f"{OUT}/{name}_w8a8.rknn"
    rknn.export_rknn(out)
    rknn.release()
    os.remove(p)
    print(f"E112 EXPORT {name} M={M} {os.path.getsize(out)/1e6:.1f}MB", flush=True)


with safe_open(BF16, framework="pt", device="cpu") as f:
    for i, info in enumerate(LAYERS):
        p = f"{PREFIX}layers.{i}."
        if info["type"] == "linear":
            l = p + "linear_attn."
            w_qkv = [f.get_tensor(l + k).float() for k in
                     ["in_proj_a.weight", "in_proj_b.weight", "in_proj_qkv.weight", "in_proj_z.weight"]]
            w_o = [f.get_tensor(l + "out_proj.weight").float()]
        else:
            a = p + "self_attn."
            w_qkv = [f.get_tensor(a + k).float() for k in ["q_proj.weight", "k_proj.weight", "v_proj.weight"]]
            w_o = [f.get_tensor(a + "o_proj.weight").float()]
        w_up = [f.get_tensor(p + "mlp." + k).float() for k in ["gate_proj.weight", "up_proj.weight"]]
        w_down = [f.get_tensor(p + "mlp.down_proj.weight").float()]
        specs = [
            ("qkv", w_qkv, 2048),
            ("o", w_o, 2048),
            ("mlp_up", w_up, 2048),
            ("mlp_down", w_down, 6144),
        ]
        for tag, ws, dim in specs:
            name = f"L{i:02d}_{tag}"
            out = f"{OUT}/{name}_w8a8.rknn"
            if os.path.exists(out) and os.path.getsize(out) > 100000:
                print(f"E112 SKIP {name}", flush=True)
                continue
            ds = cal_dataset(tag, i)
            export(name, ws, dim, ds)
print(f"E112-DONE M={M} OUT={OUT}", flush=True)
