"""P1-A v2: build Qwen3_5VisionModel standalone from BF16 visual weights, export ONNX 384x384.

Run inside WSL: source /opt/edgein-int8/env.sh && python3 export_vision_onnx.py
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

import os
SRC = Path(os.environ.get("SRC", "/home/ycg/edgein/bf16"))
OUT = Path(os.environ.get("OUTDIR", "/home/ycg/edgein/out/vision-onnx"))
SIZE, PS = int(os.environ.get("VSIZE", "384")), 16
OUT.mkdir(parents=True, exist_ok=True)

from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel, Qwen3_5VisionConfig  # noqa: E402

cfg = json.loads((SRC / "config.json").read_text())
vcfg = cfg["thinker_config"]["vision_config"]
drop = {"_name_or_path", "architectures", "id2label", "label2id", "problem_type",
        "chunk_size_feedforward", "is_encoder_decoder", "output_attentions",
        "output_hidden_states", "return_dict", "dtype"}
hf_cfg = Qwen3_5VisionConfig(**{k: v for k, v in vcfg.items() if k not in drop})
model = Qwen3_5VisionModel(hf_cfg).eval()
print("visual class:", type(model).__name__, flush=True)

prefix = "thinker.model.visual."
tensors = {}
with safe_open(SRC / "model-lm-0.safetensors", framework="pt", device="cpu") as f:
    for k in f.keys():
        if k.startswith(prefix):
            tensors[k[len(prefix):]] = f.get_tensor(k)
print(f"visual tensors in shard: {len(tensors)}", flush=True)
info = model.load_state_dict(tensors, strict=False)
missing, unexpected = list(info.missing_keys), list(info.unexpected_keys)
print(f"missing: {len(missing)} {missing[:8]}", flush=True)
print(f"unexpected: {len(unexpected)} {unexpected[:8]}", flush=True)
assert not unexpected, "unexpected keys -> naming mismatch"
assert len(missing) == 0, f"missing keys -> {missing}"
print("state dict loaded cleanly", flush=True)

sys.path.insert(0, "/opt/edgein-int8/source")
from edgeinstant.hf.processing_edgeinstant import EdgeInstantProcessor  # noqa: E402
from PIL import Image  # noqa: E402

processor = EdgeInstantProcessor.from_pretrained(str(SRC), local_files_only=True)
img = Image.new("RGB", (SIZE, SIZE), (220, 30, 30))
inputs = processor(images=img, return_tensors="pt")
pv, grid = inputs["pixel_values"], inputs["image_grid_thw"]
print("pixel_values:", tuple(pv.shape), "| grid:", grid.tolist(), flush=True)

with torch.no_grad():
    out = model(pv.to(torch.float32), grid, return_dict=True)
    feat = out.pooler_output if hasattr(out, "pooler_output") else out.last_hidden_state
    print("visual forward output:", tuple(feat.shape), feat.dtype, flush=True)


class Wrap(torch.nn.Module):
    def __init__(self, vis, g):
        super().__init__()
        self.vis = vis
        self.register_buffer("grid", g.clone())

    def forward(self, pixel_values):
        o = self.vis(pixel_values, self.grid, return_dict=True)
        return o.pooler_output if hasattr(o, "pooler_output") else o.last_hidden_state


wrap = Wrap(model, grid)
onnx_path = OUT / f"edgein_vision_{SIZE}.onnx"

# torch 2.6 ONNX symbolic cannot handle SDPA with enable_gqa=True (vision uses 16 q-heads vs 4 kv-heads).
# Expand GQA into plain MHA during export so SDPA traces through the math path.
_orig_sdpa = torch.nn.functional.scaled_dot_product_attention


def _sdpa_no_gqa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
                 enable_gqa=False):
    if enable_gqa and query.shape[-3] != key.shape[-3]:
        rep = query.shape[-3] // key.shape[-3]
        key = key.repeat_interleave(rep, dim=-3)
        value = value.repeat_interleave(rep, dim=-3)
    return _orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                      is_causal=is_causal, scale=scale, enable_gqa=False)


torch.nn.functional.scaled_dot_product_attention = _sdpa_no_gqa

torch.onnx.export(wrap, (pv.to(torch.float32),), str(onnx_path), opset_version=17,
                  do_constant_folding=True, dynamo=False,
                  input_names=["pixel_values"], output_names=["image_embed"])
print("exported:", onnx_path, f"{onnx_path.stat().st_size/1e6:.1f} MB", flush=True)

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
o = sess.run(["image_embed"], {"pixel_values": pv.to(torch.float32).numpy()})[0]
ref = feat.float().numpy()
cos = float((o.reshape(-1) @ ref.reshape(-1)) / (np.linalg.norm(o) * np.linalg.norm(ref)))
print(f"ONNX vs torch: shape {o.shape} vs {ref.shape}, cosine={cos:.6f}", flush=True)
print("DONE", flush=True)

