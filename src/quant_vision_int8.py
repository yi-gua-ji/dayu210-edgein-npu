"""INT8 quantize vision ONNX -> RKNN + accuracy check vs fp32 ONNX reference."""
import os
import numpy as np
from rknn.api import RKNN

S = int(os.environ.get("VSIZE", "384"))
N = (S // 16) ** 2
D = 1536
ONNX = f"/opt/models/vision-onnx/edgein_vision_{S}.onnx"
CAL = f"/opt/models/vision-onnx/calib{S}/dataset.txt"
OUT = f"/opt/models/vision-onnx/edgein_vision_{S}_int8_rk3588.rknn"

rng = np.random.default_rng(11)
probe = rng.standard_normal((N, D)).astype(np.float32) * 0.5
# held-out accuracy sample: green image (not in calibration set)
import onnxruntime as ort
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
ref_fp32 = sess.run(["image_embed"], {"pixel_values": probe})[0]

rknn = RKNN(verbose=False)
rknn.config(target_platform="rk3588", quantized_algorithm="normal")
rknn.load_onnx(ONNX)
ret = rknn.build(do_quantization=True, dataset=CAL)
print("build(int8):", ret, flush=True)
rknn.export_rknn(OUT)
print("exported:", OUT, f"{os.path.getsize(OUT)/1e6:.1f} MB", flush=True)

rknn.init_runtime()
out = rknn.inference(inputs=[probe])
sim = np.asarray(out[0]).reshape(ref_fp32.shape).astype(np.float32)
cos = float((sim.reshape(-1) @ ref_fp32.reshape(-1)) / (np.linalg.norm(sim) * np.linalg.norm(ref_fp32)))
print(f"INT8 vs fp32 reference: cosine={cos:.6f} maxdiff={float(np.abs(sim-ref_fp32).max()):.4f}", flush=True)

# real green-image check (held out from calibration)
sys_path = "/opt/edgein-int8/source"
import sys
sys.path.insert(0, sys_path)
import torch
from edgeinstant.hf.processing_edgeinstant import EdgeInstantProcessor
from PIL import Image
proc = EdgeInstantProcessor.from_pretrained("/opt/models/edgein-bf16", local_files_only=True)
img = Image.new("RGB", (S, S), (30, 200, 40))
inputs = proc(images=img, return_tensors="pt")
pv = inputs["pixel_values"].to(torch.float32).numpy()
green_ref = sess.run(["image_embed"], {"pixel_values": pv})[0]
out2 = rknn.inference(inputs=[pv])
sim2 = np.asarray(out2[0]).reshape(green_ref.shape).astype(np.float32)
cos2 = float((sim2.reshape(-1) @ green_ref.reshape(-1)) / (np.linalg.norm(sim2) * np.linalg.norm(green_ref)))
print(f"INT8 green-image (held-out): cosine={cos2:.6f}", flush=True)
rknn.release()
print("DONE", flush=True)
