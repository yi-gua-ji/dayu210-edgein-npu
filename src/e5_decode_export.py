"""E5.2: export M=1 W8A8 RKNN subgraphs (single-token decode probe).
Usage: python3 src/e5_decode_export.py [layer_indices comma-separated] [lm:0|1]
"""
import os, sys, glob, json
import numpy as np
import onnx
from safetensors import safe_open
from rknn.api import RKNN

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
BASE = "/home/ycg/edgein/e4b-runtime"
OUT = "/home/ycg/edgein/e5-decode-m1"
PREFIX = "thinker.model.language_model."
LAYERS = json.load(open(f"{BASE}/manifest.json"))["layers"]
os.makedirs(OUT, exist_ok=True)
def parse_layers(s):
    if s == "none": return []
    if "-" in s:
        a, b = s.split("-"); return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]
LAYER_IDS = parse_layers(sys.argv[1]) if len(sys.argv) > 1 else [0, 3]
DO_LM = int(sys.argv[2]) if len(sys.argv) > 2 else 1
LM_RANGE = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 32]

def make_cal(cal_dir, tag, rows=8):
    d = f"{OUT}/cal_m1_{tag}_{os.getpid()}"; os.makedirs(d, exist_ok=True)
    files = []
    for p in sorted(glob.glob(cal_dir + "/c*.npy"))[:rows // 2 + 1]:
        a = np.load(p)
        for r in range(min(2, a.shape[0])):
            if len(files) >= rows: break
            fp = f"{d}/c{len(files)}.npy"
            np.save(fp, a[r:r+1].astype(np.float32))
            files.append(fp)
    ds = f"{d}/dataset.txt"
    open(ds, "w").write("\n".join(files) + "\n")
    return ds

def export(name, weights, in_dim, dataset):
    X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, in_dim])
    outs = [onnx.helper.make_tensor_value_info(f"Y{i}", onnx.TensorProto.FLOAT, [1, w.shape[0]])
            for i, w in enumerate(weights)]
    nodes, inits = [], []
    for i, w in enumerate(weights):
        nodes.append(onnx.helper.make_node("MatMul", ["X", f"W{i}"], [f"Y{i}"]))
        inits.append(onnx.numpy_helper.from_array(np.ascontiguousarray(w.T.half().numpy()), name=f"W{i}"))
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
    for i in LAYER_IDS:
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
        for tag, ws, dim in [("qkv", w_qkv, 2048), ("o", w_o, 2048),
                             ("mlp_up", w_up, 2048), ("mlp_down", w_down, 6144)]:
            name = f"L{i:02d}_{tag}"
            if os.path.exists(f"{OUT}/{name}_w8a8.rknn"): continue
            ds = make_cal(f"{BASE}/cal_L{i:02d}_{tag}", f"L{i:02d}_{tag}")
            export(name, ws, dim, ds)
    if DO_LM:
        # LM Head 32 shards, M=1
        ref = np.fromfile(f"{BASE}/ref_final.bin", dtype=np.float32).reshape(-1, 2048)
        d = f"{OUT}/cal_m1_lm_{os.getpid()}"; os.makedirs(d, exist_ok=True)
        files = []
        for r in range(min(8, ref.shape[0])):
            fp = f"{d}/c{r}.npy"; np.save(fp, ref[r:r+1]); files.append(fp)
        ds = f"{d}/dataset.txt"; open(ds, "w").write("\n".join(files) + "\n")
        embed = f.get_tensor(PREFIX + "embed_tokens.weight").float()
        chunk = 248320 // 32
        for k in range(LM_RANGE[0], LM_RANGE[1]):
            name = f"lm_head_n32_s{k}"
            if os.path.exists(f"{OUT}/{name}_w8a8.rknn"): continue
            export(name, [embed[k*chunk:(k+1)*chunk]], 2048, ds)
print("E5-DECODE-EXPORT-DONE", flush=True)
