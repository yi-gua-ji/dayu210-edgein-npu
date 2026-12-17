"""Convert audio ONNX -> RKNN (rk3588 fp16) + simulator check."""
import numpy as np
from rknn.api import RKNN

ONNX = "/opt/models/audio-onnx/edgein_audio_10s.onnx"
OUT = "/opt/models/audio-onnx/edgein_audio_10s_rk3588.rknn"

import onnxruntime as ort
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
iname = sess.get_inputs()[0].name
print("onnx input:", iname, sess.get_inputs()[0].shape, flush=True)
# deterministic probe matching mel feature stats
rng = np.random.default_rng(5)
probe = rng.standard_normal(tuple(sess.get_inputs()[0].shape)).astype(np.float32) * 0.3
ref = sess.run(None, {iname: probe})[0]
print("reference:", ref.shape, flush=True)

rknn = RKNN(verbose=False)
rknn.config(target_platform="rk3588")
rknn.load_onnx(ONNX)
rknn.build(do_quantization=False)
rknn.export_rknn(OUT)
print("exported:", OUT, flush=True)
rknn.init_runtime()
out = rknn.inference(inputs=[probe])
sim = np.asarray(out[0]).reshape(ref.shape).astype(np.float32)
cos = float((sim.reshape(-1) @ ref.reshape(-1)) / (np.linalg.norm(sim) * np.linalg.norm(ref)))
print(f"RKNN sim vs ONNX: shape {sim.shape} cosine={cos:.6f}", flush=True)
rknn.release()
print("DONE", flush=True)
