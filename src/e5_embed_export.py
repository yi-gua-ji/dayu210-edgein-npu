"""E5.3: export tied embedding table as FP16 raw binary for on-board token lookup."""
import numpy as np
from safetensors import safe_open
with safe_open("/home/ycg/edgein/bf16/model-lm-0.safetensors", framework="pt", device="cpu") as f:
    e = f.get_tensor("thinker.model.language_model.embed_tokens.weight").half().numpy()
out = "/home/ycg/edgein/e5-decode-m1/embed_fp16.bin"
e.tofile(out)
print("EXPORT embed_fp16", e.shape, e.nbytes / 1e9, "GB", flush=True)
