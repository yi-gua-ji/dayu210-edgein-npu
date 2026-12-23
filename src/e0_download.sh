#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p ~/edgein/e0-models
cd ~/edgein/e0-models
python3 - <<'PY'
from huggingface_hub import snapshot_download
import time
models = [
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.5-2B",
]
for m in models:
    t0 = time.time()
    print("DOWNLOAD", m, flush=True)
    try:
        p = snapshot_download(m, local_dir=m.replace("/", "__"),
                              allow_patterns=["*.safetensors", "*.json", "*.txt", "tokenizer*", "*.jinja"],
                              max_workers=8)
        print("DONE", m, f"{time.time()-t0:.1f}s", p, flush=True)
    except Exception as e:
        print("FAIL", m, str(e)[:200], flush=True)
PY
