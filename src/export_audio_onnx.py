"""P3-A: build Qwen3OmniMoe audio encoder + projector standalone, export fixed-10s ONNX.

Input:  input_features (1, 128, 1000) float32 mel frames (16kHz, 10s)
Output: audio_embed (n_tokens, 2048) float32
Run: source /opt/edgein-int8/env.sh && python3 export_audio_onnx.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, "/opt/edgein-int8/source")
from edgeinstant.hf.audio_model import AudioProjector, encode_audio  # noqa: E402

SRC = Path("/opt/models/edgein-bf16")
OUT = Path("/opt/models/audio-onnx")
OUT.mkdir(exist_ok=True)

from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (  # noqa: E402
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeAudioEncoderConfig,
)

cfg = json.loads((SRC / "config.json").read_text())
acfg = cfg["audio_config"]
drop = {"_name_or_path", "architectures", "id2label", "label2id", "problem_type",
        "chunk_size_feedforward", "is_encoder_decoder", "output_attentions",
        "output_hidden_states", "return_dict", "tf_legacy_loss", "task_specific_params",
        "pruned_heads", "use_bfloat16", "add_cross_attention", "cross_attention_hidden_size",
        "decoder_start_token_id", "eos_token_id", "bos_token_id", "pad_token_id", "sep_token_id",
        "prefix", "finetuning_task", "tokenizer_class", "torchscript", "dtype"}
akwargs = {k: v for k, v in acfg.items() if k not in drop}
tower_cfg = Qwen3OmniMoeAudioEncoderConfig(**akwargs)
tower = Qwen3OmniMoeAudioEncoder(tower_cfg).eval()
proj = AudioProjector(cfg["projector_config"]).eval()
print("tower:", type(tower).__name__, flush=True)

tensors = {}
with safe_open(SRC / "model-v2m-audio.safetensors", framework="pt", device="cpu") as f:
    for k in f.keys():
        if k.startswith("audio_tower."):
            tensors[k[len("audio_tory."):] if False else k[len("audio_tower."):]] = f.get_tensor(k)
info = tower.load_state_dict(tensors, strict=False)
print(f"tower missing: {info.missing_keys[:6]} unexpected: {info.unexpected_keys[:6]}", flush=True)
assert not info.unexpected_keys and not info.missing_keys, "tower weight mapping mismatch"

ptensors = {}
with safe_open(SRC / "model-v2m-audio.safetensors", framework="pt", device="cpu") as f:
    for k in f.keys():
        if k.startswith("align."):
            ptensors[k[len("align."):]] = f.get_tensor(k)
info = proj.load_state_dict(ptensors, strict=False)
print(f"proj missing: {info.missing_keys} unexpected: {info.unexpected_keys}", flush=True)
assert not info.unexpected_keys and not info.missing_keys, "projector weight mapping mismatch"
print("weights loaded cleanly", flush=True)

# ---- fixed 10 s input through the official processor ----
from edgeinstant.hf.processing_edgeinstant import EdgeInstantProcessor  # noqa: E402
processor = EdgeInstantProcessor.from_pretrained(str(SRC), local_files_only=True)
sr = 16000
t = np.arange(sr * 10) / sr
wav = (3000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
inputs = processor(audio=wav, sampling_rate=sr, return_tensors="pt")
feat = inputs["input_features"].to(torch.float32)
mask = inputs["feature_attention_mask"]
print("input_features:", tuple(feat.shape), "| mask sum:", int(mask.sum()), flush=True)

with torch.no_grad():
    hidden = encode_audio(tower, feat, mask)
    emb = proj(hidden)
    print("audio embed:", tuple(emb.shape), emb.dtype, flush=True)
NTOK = emb.shape[0]
print("audio tokens for 10 s:", NTOK, flush=True)


class AudioWrap(torch.nn.Module):
    """Precompute all chunk metadata as constants; fixed 10 s input only."""

    def __init__(self, tw, pj, feat, mask):
        super().__init__()
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            chunk_and_pad_features,
            get_audio_cu_seqlens,
            get_valid_indices,
        )
        self.tw = tw
        self.pj = pj
        self.T = int(mask.sum())                    # 1000 valid frames
        self.register_buffer("Tb", torch.tensor(self.T, dtype=torch.long))
        lengths = torch.tensor([self.T], dtype=torch.long)
        self.register_buffer("lens", lengths.clone())
        feat2 = feat[0][:, :self.T]                     # (128, T) 2D, batch stripped
        padded, chunks = chunk_and_pad_features(feat2, lengths, tw.n_window)
        valid = get_valid_indices(chunks)
        offsets = get_audio_cu_seqlens(chunks, lengths, tw.n_window_infer, tw.n_window)
        self.register_buffer("chunks", chunks.clone())
        self.register_buffer("valid", valid.clone())
        self.register_buffer("offsets", offsets.clone())
        self.register_buffer("n_chunks", torch.tensor(padded.shape[0], dtype=torch.long))
        self.register_buffer("chunk_len", torch.tensor(padded.shape[2], dtype=torch.long))
        # torch records split(conv_chunksize) even when the dim is smaller (eager clamps, ONNX doesn't)
        tw.conv_chunksize = int(padded.shape[0])

    def forward(self, input_features):  # (1,128,1003) mel frames
        x = input_features[0][:, :self.T]              # (128, T) strip batch + pad frames
        # rebuild `padded` from the input with traceable reshape ops (exact-multiple case: no pad)
        padded = x.reshape(128, self.n_chunks, self.chunk_len).permute(1, 0, 2)  # (chunks,128,clen)
        hidden = self.tw(
            input_features=x,
            feature_lens=self.lens,
            padded_feature=padded,
            chunk_lengths=self.chunks,
            valid_indices=self.valid,
            cu_seqlens=self.offsets,
        ).last_hidden_state
        return self.pj(hidden)


wrap = AudioWrap(tower, proj, feat, mask)
onnx_path = OUT / f"edgein_audio_10s.onnx"

# torch 2.6 ONNX symbolic cannot trace SDPA with enable_gqa=True; expand to plain MHA.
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

torch.onnx.export(wrap, (feat,), str(onnx_path), opset_version=17,
                  do_constant_folding=True, input_names=["input_features"],
                  output_names=["audio_embed"])
print("exported:", onnx_path, f"{onnx_path.stat().st_size/1e6:.1f} MB", flush=True)

import onnxruntime as ort  # noqa: E402
sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
o = sess.run(["audio_embed"], {"input_features": feat.numpy()})[0]
ref = emb.float().numpy()
cos = float((o.reshape(-1) @ ref.reshape(-1)) / (np.linalg.norm(o) * np.linalg.norm(ref)))
print(f"ONNX vs torch: shape {o.shape} vs {ref.shape}, cosine={cos:.6f}", flush=True)
print("DONE", flush=True)
