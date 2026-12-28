"""E8.7: RKNN auto-hybrid W8A8/FP16 quantization of the RVQ Codec decoder.

RKNN's quantized_hybrid_level automatically falls back sensitive layers to FP16
to meet auto_hybrid_cos_thresh. Run on chunge: python3 src/e87_codec_hybrid.py
"""
import os, sys, time
import numpy as np
from rknn.api import RKNN

ROOT = "/home/ycg/edgein"
OUT = ROOT + "/out"
ONNX = OUT + "/edgein_codec_clean.onnx"
CAL = ROOT + "/e83_calib/dataset.txt"
LEVEL = int(os.environ.get("E87_LEVEL", "1"))
THRESH = float(os.environ.get("E87_THRESH", "0.995"))
DTYPE = os.environ.get("E87_DTYPE", "w8a8")
dst = (f"{OUT}/edgein_codec_hybrid_L{LEVEL}.rknn" if DTYPE == "w8a8" and LEVEL > 0
       else f"{OUT}/edgein_codec_{DTYPE}.rknn")

codes64 = np.fromfile(f"{OUT}/e81_codes.bin", np.int64).reshape(1, -1, 16)
codes = codes64[:, :8].astype(np.int32)
ref = np.fromfile(f"{OUT}/e83_ref_pcm.bin", np.float32)

r = RKNN(verbose=False)
ret = r.config(target_platform="rk3588", quantized_dtype=DTYPE,
               quantized_algorithm="normal",
               quantized_hybrid_level=(LEVEL if DTYPE == "w8a8" else 0),
               auto_hybrid_cos_thresh=THRESH)
print("E87 CONFIG", ret, "dtype", DTYPE, "level", LEVEL, "thresh", THRESH, flush=True)
assert r.load_onnx(ONNX) == 0, "load_onnx failed"
t0 = time.perf_counter()
assert r.build(do_quantization=True, dataset=CAL) == 0, "build failed"
r.export_rknn(dst)
print("E87 SIZE", os.path.getsize(dst) / 1e6, "MB", f"build={time.perf_counter()-t0:.1f}s", flush=True)
assert r.init_runtime(target=None) == 0, "sim init failed"
out = np.asarray(r.inference(inputs=[codes])[0])
if out.dtype != np.int8:
    sim = out.astype(np.float32).reshape(-1)
    cos = float(ref @ sim / (np.linalg.norm(ref) * np.linalg.norm(sim) + 1e-30))
    print(f"E87 SIM cos={cos:.8f} peak={np.abs(sim).max():.5f} rms={np.sqrt((sim*sim).mean()):.5f}", flush=True)
else:
    print("E87 SIM raw int8", out.shape, out.min(), out.max(), flush=True)
r.release()
