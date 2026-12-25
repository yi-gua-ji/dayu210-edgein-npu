"""E7.7: official StateHead input reference (Thinker first 8 layers + final norm)."""
import os, sys, json, types, numpy as np, torch
from safetensors.torch import load_file
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder, Qwen3OmniMoeAudioEncoderConfig)
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
sys.path.insert(0, "/home/ycg/edgein")
sys.path.insert(0, "/home/ycg/edgein/bf16")
from edgeinstant.hf.audio_model import AudioProjector
from edgeinstant.runtime.hf import run_layers

BF16 = "/home/ycg/edgein/bf16"
OUT = "/home/ycg/edgein/out"
torch.set_num_threads(8)
cfg = json.load(open(f"{BF16}/config.json"))
tc = cfg["thinker_config"]["text_config"]
drop = {"_name_or_path", "architectures", "dtype", "torch_dtype", "transformers_version"}
lm = Qwen3_5TextModel(Qwen3_5TextConfig(**{k: v for k, v in tc.items() if k not in drop})).eval()
w_lm = load_file(f"{BF16}/model-lm-0.safetensors")
prefix = "thinker.model.language_model."
sd = {k[len(prefix):]: v for k, v in w_lm.items() if k.startswith(prefix)}
info = lm.load_state_dict(sd, strict=False)
print("E77 LM load:", len(sd), "missing", len(info.missing_keys), "unexpected", len(info.unexpected_keys),
      info.missing_keys[:5], flush=True)

# audio tower + align
ac = dict(cfg["audio_config"])
for k in ("dtype", "torch_dtype", "_attn_implementation"):
    ac.pop(k, None)
acfg = Qwen3OmniMoeAudioEncoderConfig(**ac)
acfg._attn_implementation = "eager"
tower = Qwen3OmniMoeAudioEncoder(acfg).eval()
proj = AudioProjector(cfg["projector_config"]).eval()
wa = load_file(f"{BF16}/model-v2m-audio.safetensors")
tower.load_state_dict({k[len("audio_tower."):]: v for k, v in wa.items() if k.startswith("audio_tower.")}, strict=True)
proj.load_state_dict({k[len("align."):]: v for k, v in wa.items() if k.startswith("align.")}, strict=True)
print("E77 AUDIO TOWER + ALIGN LOADED", flush=True)

# state prefix ids from processor
pkg = types.ModuleType("rel"); pkg.__path__ = [BF16]; sys.modules["rel"] = pkg
from rel.processing_edgeinstant import EdgeInstantProcessor
processor = EdgeInstantProcessor.from_pretrained(BF16, local_files_only=True)
prefix_ids = list(processor.state_prefix_ids)
pad_id = cfg["audio_pad_id"]
print("E77 state_prefix_ids:", prefix_ids, "len", len(prefix_ids), "audio_pad_id", pad_id, flush=True)

# 48 audio vectors from mel_voice0.bin (400 frames, 8 chunks x 50)
MEL_FRAMES, SLOTS, CHUNKS, CF = 400, 48, 8, 50
mel = torch.from_numpy(np.fromfile(f"{OUT}/mel_voice0.bin", np.float32).reshape(1, 128, 403)[:, :, :MEL_FRAMES].copy())
chunks = mel.reshape(1, 128, CHUNKS, CF).transpose(1, 2).reshape(CHUNKS, 128, CF).contiguous()
with torch.no_grad():
    hidden = tower(input_features=mel, feature_lens=torch.full((1,), MEL_FRAMES, dtype=torch.long),
                   padded_feature=chunks, chunk_lengths=torch.full((CHUNKS,), CF, dtype=torch.long),
                   valid_indices=torch.arange(SLOTS, dtype=torch.long),
                   cu_seqlens=torch.tensor([0, SLOTS], dtype=torch.int32)).last_hidden_state
    vectors = proj(hidden).reshape(1, SLOTS, 2048)
    print("E77 vectors", tuple(vectors.shape), "norm", float(vectors.norm()), flush=True)

    ids = torch.tensor([[*prefix_ids, *([pad_id] * SLOTS)]], dtype=torch.long)
    embeds = lm.embed_tokens(ids)
    embeds = embeds.masked_scatter(ids.eq(pad_id).unsqueeze(-1).expand_as(embeds), vectors)
    L = embeds.shape[1]
    np.array(embeds.reshape(-1), np.float32).tofile(f"{OUT}/e77_official_embeds.bin")
    pos = torch.arange(L, device=embeds.device)[None]
    output, _ = run_layers(lm, embeds, pos, pos.expand(3, 1, -1), None, depth=8)
    feats = output[:, -SLOTS:].float()
    print("E77 feats", tuple(feats.shape), "norm", float(feats.norm()), flush=True)
    np.array(feats.reshape(-1), np.float32).tofile(f"{OUT}/e77_official_feats.bin")

    pkg2 = types.ModuleType("edgein_release"); pkg2.__path__ = [BF16]; sys.modules["edgein_release"] = pkg2
    from edgein_release.modeling_edgeinstant_duplex import StateHead
    wd = load_file(f"{BF16}/model-duplex.safetensors")
    sw = {k[len("state_head."):]: v for k, v in wd.items() if k.startswith("state_head.")}
    sh = StateHead(2048, 256, 2, 4, classes=8, flag_history=False, since_stop=True, since_bc=True).eval()
    sh.load_state_dict(sw, strict=True)
    rows = sh(feats, torch.tensor([0]), torch.zeros(48, dtype=torch.long), torch.tensor([0]),
              torch.zeros(1, dtype=torch.long))
    pr = rows[0, :6].softmax(-1)
    bc, en = torch.sigmoid(rows[0, 6]), torch.sigmoid(rows[0, 7])
    print("E77 OFFICIAL probs6:", pr.numpy().round(4), "bc", round(float(bc), 4), "en", round(float(en), 4), flush=True)
np.array(np.concatenate([pr.numpy(), [float(bc), float(en), 4.0, 3.0]]), np.float32).tofile(f"{OUT}/e77_official_state.bin")
print("E77-DONE", flush=True)
