"""E0: convert a HF model to RKLLM W8A8 (3-core RK3588) for prefill comparison."""
import os
import sys
import time
from rkllm.api import RKLLM

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

model = sys.argv[1]
out = sys.argv[2]
dataset = sys.argv[3] if len(sys.argv) > 3 else "/opt/rkllm/data_quant.json"

t0 = time.time()
llm = RKLLM()
ret = llm.load_huggingface(model=model, model_lora=None, device="cuda",
                           dtype="bfloat16", custom_config=None, load_weight=True)
print("load_huggingface ->", ret, flush=True)
if ret != 0:
    raise SystemExit(ret)
ret = llm.build(do_quantization=True, optimization_level=1, quantized_dtype="W8A8",
                quantized_algorithm="normal", target_platform="RK3588",
                num_npu_core=3, extra_qparams=None, dataset=dataset,
                hybrid_rate=0, max_context=4096)
print("build ->", ret, f"{time.time()-t0:.1f}s", flush=True)
if ret != 0:
    raise SystemExit(ret)
ret = llm.export_rkllm(out)
print("export ->", ret, out, f"{time.time()-t0:.1f}s", flush=True)
if ret != 0:
    raise SystemExit(ret)
print("E0-CONVERT-OK", flush=True)
