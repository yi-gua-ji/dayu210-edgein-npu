"""E5.1: export tied LM Head (embed_tokens 248320x2048) as W8A8 RKNN subgraph,
plus PyTorch reference logits/top1 for accuracy check on board.
"""
import os, json
import numpy as np
import torch
import onnx
from safetensors import safe_open
from rknn.api import RKNN

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
PREFIX = "thinker.model.language_model."
OUT = "/home/ycg/edgein/e5-lmhead"
M = 64
os.makedirs(OUT, exist_ok=True)

# 1. Real final_norm activations for calibration
cal_dir = f"{OUT}/cal"
os.makedirs(cal_dir, exist_ok=True)
cal_arrays = []
for p in ["/home/ycg/edgein/e4b-runtime/ref_final.bin",
          "/home/ycg/edgein/e4b-runtime-m256/ref_final.bin"]:
    if os.path.exists(p):
        a = np.fromfile(p, dtype=np.float32).reshape(-1, 2048)
        for s in range(0, len(a), M):
            blk = a[s:s + M]
            if blk.shape[0] == M: cal_arrays.append(blk)
        print("CALIB source", p, a.shape, flush=True)
lines = []
for i, a in enumerate(cal_arrays):
    fp = f"{cal_dir}/c{i}.npy"
    np.save(fp, a)
    lines.append(fp)
dataset = f"{cal_dir}/dataset.txt"
open(dataset, "w").write("\n".join(lines) + "\n")

with safe_open(BF16, framework="pt", device="cpu") as f:
    embed = f.get_tensor(PREFIX + "embed_tokens.weight").float()  # [248320, 2048]
print("embed", embed.shape, flush=True)

# 2. PyTorch reference logits for the M=64 slice
ref_final = np.fromfile("/home/ycg/edgein/e4b-runtime/ref_final.bin", dtype=np.float32).reshape(M, 2048)
with torch.no_grad():
    logits = torch.from_numpy(ref_final) @ embed.T
logits_np = logits.numpy().astype(np.float32)
logits_np.tofile(f"{OUT}/ref_logits.bin")
np.argmax(logits_np, axis=1).astype(np.int32).tofile(f"{OUT}/ref_top1.bin")
print("REF logits", logits_np.shape, "norm=%.4f" % np.linalg.norm(logits_np), flush=True)

# 3. Export ONNX: X[M,2048] @ W[2048,248320] -> Y[M,248320]
X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [M, 2048])
Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [M, 248320])
# BF16 -> FP16 is lossless for typical embedding magnitudes and keeps ONNX < 2GB protobuf limit
W = onnx.numpy_helper.from_array(np.ascontiguousarray(embed.T.half().numpy()), name="W")
g = onnx.helper.make_graph([onnx.helper.make_node("MatMul", ["X", "W"], ["Y"])],
                           "lm_head", [X], [Y], [W])
m = onnx.helper.make_model(g, opset_imports=[onnx.helper.make_opsetid("", 17)])
m.ir_version = 8
onnx.checker.check_model(m)
onnx_path = f"{OUT}/lm_head.onnx"
onnx.save(m, onnx_path)
print("ONNX saved %.1f MB" % (os.path.getsize(onnx_path) / 1e6), flush=True)

# 4. RKNN W8A8 conversion
rknn = RKNN(verbose=False)
rknn.config(target_platform="rk3588", quantized_dtype="w8a8", quantized_algorithm="normal")
assert rknn.load_onnx(onnx_path) == 0, "load_onnx"
assert rknn.build(do_quantization=True, dataset=dataset) == 0, "build"
out = f"{OUT}/lm_head_w8a8.rknn"
rknn.export_rknn(out)
rknn.release()
print("EXPORT lm_head_w8a8 %.1f MB" % (os.path.getsize(out) / 1e6), flush=True)
os.remove(onnx_path)
print("E5-LMHEAD-EXPORT-DONE", flush=True)
