"""Extract the EdgeIn Thinker text backbone (Qwen3.5) into a standalone
text-only HF checkpoint for rkllm-toolkit conversion.

Source: BF16 release shard model-lm-0.safetensors with keys
  thinker.model.language_model.<rest>   -> model.<rest>
All tensors are copied as-is (bfloat16), no model load required.
"""
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

SRC = Path("/opt/models/edgein-bf16")
DST = Path("/opt/models/qwen35-text")
PREFIX = "thinker.model.language_model."

DST.mkdir(exist_ok=True)

src_file = SRC / "model-lm-0.safetensors"
tensors = {}
embed_shape = None
n_layers = 0
with safe_open(src_file, framework="pt", device="cpu") as f:
    keys = list(f.keys())
    print(f"source keys: {len(keys)}")
    for k in keys:
        if not k.startswith(PREFIX):
            continue
        t = f.get_tensor(k)
        new = "model." + k[len(PREFIX):]
        tensors[new] = t
        if k.endswith("embed_tokens.weight"):
            embed_shape = tuple(t.shape)
        if ".layers." in k:
            n_layers = max(n_layers, int(k.split(".layers.")[1].split(".")[0]) + 1)

print(f"extracted: {len(tensors)} tensors, layers={n_layers}, embed_shape={embed_shape}")
assert embed_shape is not None and n_layers > 0

# lm_head is tied in EdgeIn thinker (no separate key). Duplicate it explicitly
# so the converted model carries its own output head.
if "lm_head.weight" not in tensors:
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].clone()

meta = {"format": "pt"}
save_file(tensors, str(DST / "model.safetensors"), metadata=meta)
print(f"saved {DST / 'model.safetensors'}")

# ---- config.json from thinker_config.text_config ----
cfg = json.loads((SRC / "config.json").read_text())
text = cfg["thinker_config"]["text_config"]
text["architectures"] = ["Qwen3_5ForCausalLM"]
text["model_type"] = "qwen3_5_text"
text["torch_dtype"] = "bfloat16"
text["tie_word_embeddings"] = True
text["vocab_size"] = embed_shape[0]
text.pop("_name_or_path", None)
# drop HF bookkeeping that does not belong in a release config
for bad in ("id2label", "label2id", "chunk_size_feedforward", "is_encoder_decoder"):
    text.pop(bad, None)
(DST / "config.json").write_text(json.dumps(text, indent=2, ensure_ascii=False))

# ---- tokenizer + chat template ----
for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
    s = SRC / f
    if s.exists():
        shutil.copy(s, DST / f)
print("done:", sorted(p.name for p in DST.iterdir()))
