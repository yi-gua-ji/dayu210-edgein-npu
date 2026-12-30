"""E9.4: encode the real RKLLM answer text into Thinker token ids for E6 hidden-state extraction."""
import numpy as np
from transformers import AutoTokenizer

ROOT = "/home/ycg/edgein"
TEXT = ("画面中的手机处于闭合（折叠）状态。"
        "铰链和连接处采用了深色、带有纹理的材质，与浅色屏幕形成强烈对比。")
tok = AutoTokenizer.from_pretrained(ROOT + "/bf16", local_files_only=True)
ids = tok.encode(TEXT, add_special_tokens=False)[:24]
print("E94 TOKENS", len(ids), ids, [tok.decode([i]) for i in ids], flush=True)
np.array(ids, dtype=np.int32).tofile(ROOT + "/out/e94_tokens.bin")
