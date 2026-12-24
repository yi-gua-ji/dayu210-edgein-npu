"""E5.1b: split tied LM Head into 8 vocab shards (31040 each) to avoid RKNN
'channel is too large, fallback to cpu' on the 248320-wide output.
"""
import os, sys
import numpy as np
import onnx
from safetensors import safe_open
from rknn.api import RKNN

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
PREFIX = "thinker.model.language_model."
OUT = "/home/ycg/edgein/e5-lmhead"
M = 64
NSPLIT = int(sys.argv[2]) if len(sys.argv) > 2 else 8
VOCAB = 248320
CHUNK = VOCAB // NSPLIT
k = int(sys.argv[1])
TAG = "" if NSPLIT == 8 else f"n{NSPLIT}_"
dataset = f"{OUT}/cal/dataset.txt"

with safe_open(BF16, framework="pt", device="cpu") as f:
    w = f.get_tensor(PREFIX + "embed_tokens.weight")[k*CHUNK:(k+1)*CHUNK].float()

X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [M, 2048])
Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [M, CHUNK])
W = onnx.numpy_helper.from_array(np.ascontiguousarray(w.T.half().numpy()), name="W")
g = onnx.helper.make_graph([onnx.helper.make_node("MatMul", ["X", "W"], ["Y"])],
                           f"lm_head_s{k}", [X], [Y], [W])
m = onnx.helper.make_model(g, opset_imports=[onnx.helper.make_opsetid("", 17)])
m.ir_version = 8
onnx.checker.check_model(m)
p = f"{OUT}/lm_head_s{k}.onnx"
onnx.save(m, p)

rknn = RKNN(verbose=False)
rknn.config(target_platform="rk3588", quantized_dtype="w8a8", quantized_algorithm="normal")
assert rknn.load_onnx(p) == 0, f"load_onnx {k}"
assert rknn.build(do_quantization=True, dataset=dataset) == 0, f"build {k}"
out = f"{OUT}/lm_head_{TAG}s{k}_w8a8.rknn"
rknn.export_rknn(out)
rknn.release()
os.remove(p)
print(f"EXPORT shard {k} {os.path.getsize(out)/1e6:.1f}MB", flush=True)
