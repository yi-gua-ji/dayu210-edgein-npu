"""E8.3: convert edgein_codec.onnx to RK3588 FP16 RKNN and check simulator accuracy."""
import os, time
import numpy as np
from rknn.api import RKNN

ROOT = "/home/ycg/edgein"
ONNX = ROOT + "/out/edgein_codec_clean.onnx"
OUT = ROOT + "/out/edgein_codec_fp16.rknn"
ref = np.fromfile(ROOT + "/out/e83_ref_pcm.bin", np.float32)
codes = np.fromfile(ROOT + "/out/e83_codes.bin", np.int64).reshape(1, -1, 16).astype(np.int32)
print("E83-RKNN in", codes.shape, codes.dtype, "ref", ref.shape, flush=True)

rknn = RKNN(verbose=False)
rknn.config(target_platform="rk3588", float_dtype="float16")
t0 = time.perf_counter()
assert rknn.load_onnx(ONNX) == 0, "load_onnx failed"
assert rknn.build(do_quantization=False) == 0, "build failed"
rknn.export_rknn(OUT)
print(f"E83-RKNN BUILD {time.perf_counter()-t0:.1f}s size={os.path.getsize(OUT)/1e6:.1f}MB", flush=True)
assert rknn.init_runtime() == 0, "init_runtime failed"
out = rknn.inference(inputs=[codes])
got = np.asarray(out[0], dtype=np.float32).reshape(-1)
d = np.abs(ref - got)
cos = float(ref @ got / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-30))
print(f"E83-RKNN SIM vs TORCH n={len(got)} cos={cos:.8f} maxdiff={d.max():.6f} "
      f"rms_diff={np.sqrt((d*d).mean()):.6f} peak={np.abs(got).max():.5f} "
      f"rms={np.sqrt((got*got).mean()):.5f}", flush=True)
rknn.release()
