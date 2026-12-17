"""Validate INT8 vision rknn with IN-DISTRIBUTION input (red image from calibration set)."""
import numpy as np
from rknn.api import RKNN

S = 384
N, D = (S // 16) ** 2, 1536
INT8 = f"/opt/models/vision-onnx/edgein_vision_{S}_int8_rk3588.rknn"
ONNX = f"/opt/models/vision-onnx/edgein_vision_{S}.onnx"

red = np.load(f"/opt/models/vision-onnx/calib{S}/calib_0.npy").astype(np.float32).reshape(N, D)
noise = np.load(f"/opt/models/vision-onnx/calib{S}/calib_11.npy").astype(np.float32).reshape(N, D)

import onnxruntime as ort
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
ref_red = sess.run(["image_embed"], {"pixel_values": red})[0]
ref_noise = sess.run(["image_embed"], {"pixel_values": noise})[0]

rknn = RKNN(verbose=False)
rknn.config(target_platform="rk3588", quantized_algorithm="normal")
rknn.load_onnx(ONNX)
rknn.build(do_quantization=True, dataset=f"/opt/models/vision-onnx/calib{S}/dataset.txt")
rknn.init_runtime()
for name, x, ref in (("red (in-dist)", red, ref_red), ("noise (in-dist calib)", noise, ref_noise)):
    out = rknn.inference(inputs=[x])
    sim = np.asarray(out[0]).reshape(ref.shape).astype(np.float32)
    cos = float((sim.reshape(-1) @ ref.reshape(-1)) / (np.linalg.norm(sim) * np.linalg.norm(ref)))
    print(f"{name}: INT8 vs fp32 cosine={cos:.6f}", flush=True)
rknn.release()
print("DONE", flush=True)
