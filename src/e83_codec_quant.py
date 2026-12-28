"""E8.3-B: W8A8 quantize edgein_codec_clean.onnx and check simulator accuracy."""
import os, time
import numpy as np
import onnxruntime as ort
from rknn.api import RKNN

OUT = "/home/ycg/edgein/out"
CAL = "/home/ycg/edgein/e83_calib"
os.makedirs(CAL, exist_ok=True)
ONNX = f"{OUT}/edgein_codec_clean.onnx"

codes64 = np.fromfile(f"{OUT}/e81_codes.bin", np.int64).reshape(1, -1, 16)
lines = []
for i in range(32):
    x = codes64[:, (i * 3) % (codes64.shape[1] - 7):(i * 3) % (codes64.shape[1] - 7) + 8].astype(np.int32)
    p = f"{CAL}/codes_{i:02d}.npy"
    np.save(p, x)
    lines.append(p)
with open(f"{CAL}/dataset.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("E83Q CALIB", len(lines), "windows", flush=True)

ref = np.fromfile(f"{OUT}/e83_ref_pcm.bin", np.float32)
codes = codes64[:, :8].astype(np.int32)
r = RKNN(verbose=False)
r.config(target_platform="rk3588", quantized_dtype="w8a8", quantized_algorithm="normal")
assert r.load_onnx(ONNX) == 0, "load_onnx failed"
t0 = time.perf_counter()
ret = r.build(do_quantization=True, dataset=f"{CAL}/dataset.txt")
print("E83Q BUILD ret", ret, f"{time.perf_counter()-t0:.1f}s", flush=True)
assert ret == 0, "build failed"
out_path = f"{OUT}/edgein_codec_w8a8.rknn"
r.export_rknn(out_path)
print("E83Q SIZE", os.path.getsize(out_path)/1e6, "MB", flush=True)
assert r.init_runtime(target=None) == 0, "sim init failed"
out = np.asarray(r.inference(inputs=[codes])[0])
print("E83Q RAW out", out.shape, out.dtype, "min", out.min(), "max", out.max(), flush=True)
if out.dtype != np.int8:
    sim = out.astype(np.float32).reshape(-1)
    cos = float(ref @ sim / (np.linalg.norm(ref) * np.linalg.norm(sim) + 1e-30))
    print(f"E83Q SIM vs TORCH cos={cos:.8f} peak={np.abs(sim).max():.5f} rms={np.sqrt((sim*sim).mean()):.5f}", flush=True)
r.release()
