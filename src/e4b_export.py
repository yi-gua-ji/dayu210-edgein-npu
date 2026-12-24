"""E4b: batch export W8A8 RKNN subgraphs for all 24 Thinker layers.

Usage: python3 src/e4b_export.py <start_layer> <end_layer>
"""
import os, sys, json
import numpy as np
import onnx
from safetensors import safe_open
from rknn.api import RKNN

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
OUT = sys.argv[3] if len(sys.argv) > 3 else "/home/ycg/edgein/e4b-runtime"
M = int(sys.argv[4]) if len(sys.argv) > 4 else 64
PREFIX = "thinker.model.language_model."
LAYERS = json.load(open(f"{OUT}/manifest.json"))["layers"]
start, end = int(sys.argv[1]), int(sys.argv[2])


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
    print(f"EXPORT {name} {os.path.getsize(out)/1e6:.1f}MB", flush=True)


with safe_open(BF16, framework="pt", device="cpu") as f:
    for i in range(start, end):
        info = LAYERS[i]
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
                print(f"SKIP {name}", flush=True)
                continue
            ds = f"{OUT}/cal_L{i:02d}_{'qkv' if tag=='qkv' else ('o' if tag=='o' else tag)}/dataset.txt"
            export(name, ws, dim, ds)
print(f"E4B-EXPORT-{start}-{end}-DONE", flush=True)
