"""P1-B: convert edgein vision ONNX -> RKNN (rk3588, fp16) + simulator numerical check.

Run in rknn232-venv WSL: /opt/rknn232-venv/bin/python3 convert_vision_rknn.py
"""
import numpy as np
import os
from rknn.api import RKNN

VSIZE = int(os.environ.get("VSIZE", "384"))
ONNX = f"/opt/models/vision-onnx/edgein_vision_{VSIZE}.onnx"
OUT = f"/opt/models/vision-onnx/edgein_vision_{VSIZE}_rk3588.rknn"
N, D = (VSIZE // 16) ** 2, 1536

rng = np.random.default_rng(7)
probe = rng.standard_normal((N, D)).astype(np.float32) * 0.5

# ---- reference via onnxruntime ----
import onnxruntime as ort
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
ref = sess.run(["image_embed"], {"pixel_values": probe})[0]
print("reference:", ref.shape, flush=True)

# ---- convert ----
rknn = RKNN(verbose=False)
ret = rknn.config(target_platform="rk3588")
print("config:", ret, flush=True)
ret = rknn.load_onnx(ONNX, inputs=["pixel_values"], input_size_list=[[N, D]])
print("load_onnx:", ret, flush=True)
ret = rknn.build(do_quantization=False)
print("build:", ret, flush=True)
ret = rknn.export_rknn(OUT)
print("export_rknn:", ret, OUT, flush=True)

# ---- simulator check ----
ret = rknn.init_runtime()
print("init_runtime:", ret, flush=True)
out = rknn.inference(inputs=[probe])
sim = np.asarray(out[0]).reshape(ref.shape).astype(np.float32)
cos = float((sim.reshape(-1) @ ref.reshape(-1)) / (np.linalg.norm(sim) * np.linalg.norm(ref)))
diff = float(np.abs(sim - ref).max())
print(f"RKNN sim vs ONNX: shape {sim.shape} cosine={cos:.6f} maxdiff={diff:.6f}", flush=True)
rknn.release()
print("DONE", flush=True)

