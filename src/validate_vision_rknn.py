"""P1-B validate: rknn simulator inference vs ONNX reference (same seeded probe)."""
import numpy as np
from rknn.api import RKNN

RKNN_PATH = "/opt/models/vision-onnx/edgein_vision_384_rk3588.rknn"
ONNX = "/opt/models/vision-onnx/edgein_vision_384.onnx"
N, D = 576, 1536

rng = np.random.default_rng(7)
probe = rng.standard_normal((N, D)).astype(np.float32) * 0.5

import onnxruntime as ort
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
ref = sess.run(["image_embed"], {"pixel_values": probe})[0]

rknn = RKNN(verbose=False)
ret = rknn.load_rknn(RKNN_PATH)
print("load_rknn:", ret, flush=True)
ret = rknn.init_runtime()
print("init_runtime:", ret, flush=True)
out = rknn.inference(inputs=[probe])
sim = np.asarray(out[0]).reshape(ref.shape).astype(np.float32)
cos = float((sim.reshape(-1) @ ref.reshape(-1)) / (np.linalg.norm(sim) * np.linalg.norm(ref)))
diff = float(np.abs(sim - ref).max())
print(f"RKNN sim vs ONNX: shape {sim.shape} cosine={cos:.6f} maxdiff={diff:.6f}", flush=True)
rknn.release()
print("DONE", flush=True)
