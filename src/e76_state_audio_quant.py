"""E7.6-C: W8A8 quantize 48-token state_audio ONNX to RKNN and check simulator accuracy."""
import os, numpy as np, onnxruntime as ort
from rknn.api import RKNN

OUT = "/home/ycg/edgein/out"
CAL = "/home/ycg/edgein/e76_calib"
os.makedirs(CAL, exist_ok=True)
onnx_path = f"{OUT}/edgein_state_audio.onnx"

# Calibration set derived from the real mel window (scales, shifts, noise).
base = np.fromfile(f"{OUT}/e76_mel400.bin", np.float32).reshape(1, 128, 400)
rng = np.random.default_rng(42)
lines = []
for i in range(24):
    x = base * float(rng.uniform(0.6, 1.4)) + rng.normal(0, 0.01, base.shape).astype(np.float32)
    p = f"{CAL}/mel_{i:02d}.npy"
    np.save(p, x.astype(np.float32))
    lines.append(p)
with open(f"{CAL}/dataset.txt", "w") as f:
    f.write("\n".join(lines) + "\n")

r = RKNN(verbose=False)
r.config(target_platform="rk3588", quantized_dtype="w8a8", quantized_algorithm="normal")
r.load_onnx(onnx_path)
ret = r.build(do_quantization=True, dataset=f"{CAL}/dataset.txt")
print("E76 QUANT BUILD", ret, flush=True)
out_path = f"{OUT}/edgein_state_audio_w8a8.rknn"
r.export_rknn(out_path)
r.init_runtime(target=None)

s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
ref = s.run(["audio_embed"], {"input_features": base})[0].reshape(-1)
sim = np.asarray(r.inference(inputs=[base])[0]).reshape(-1).astype(np.float32)
cos = float((ref @ sim) / (np.linalg.norm(ref) * np.linalg.norm(sim)))
print(f"E76 W8A8 sim vs ONNX cos={cos:.6f} norm_ref={np.linalg.norm(ref):.4f} norm_sim={np.linalg.norm(sim):.4f}", flush=True)
r.release()
