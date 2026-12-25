"""E7.5: real acoustic frontend -> StateHead -> DecisionHead end-to-end on CPU."""
import os, sys, json, types, numpy as np, torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder, get_audio_cu_seqlens, get_valid_indices)
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
sys.path.insert(0, "/home/ycg/edgein")
sys.path.insert(0, "/home/ycg/edgein/bf16")
from edgeinstant.hf.audio_model import AudioProjector
from edgeinstant.runtime.decision import DecisionHead, DecisionArchitecture, position_features, choose_action, ACTIONS

BF16 = "/home/ycg/edgein/bf16"
OUT = "/home/ycg/edgein/e73_data"
torch.set_num_threads(8)
cfg = json.load(open(f"{BF16}/config.json"))
ac = cfg["audio_config"]; pc = cfg["projector_config"]; dc = cfg["duplex_config"]["decision"]
ac_cfg = Qwen3OmniMoeAudioEncoderConfig(**ac)
ac_cfg._attn_implementation = "eager"

# 1. Audio tower + align (weights from model-v2m-audio.safetensors)
tower = Qwen3OmniMoeAudioEncoder(ac_cfg).eval()
align = AudioProjector(pc).eval()
w_audio = load_file(f"{BF16}/model-v2m-audio.safetensors")
tw = {k[len("audio_tower."):]: v for k, v in w_audio.items() if k.startswith("audio_tower.")}
aw = {k[len("align."):]: v for k, v in w_audio.items() if k.startswith("align.")}
tower.load_state_dict(tw, strict=True); align.load_state_dict(aw, strict=True)
print("E75 AUDIO TOWER + ALIGN LOADED", len(tw), len(aw), flush=True)

# 2. StateHead (weights from model-duplex.safetensors)
pkg = types.ModuleType("edgein_release"); pkg.__path__ = [BF16]; sys.modules["edgein_release"] = pkg
from edgein_release.modeling_edgeinstant_duplex import StateHead
w_duplex = load_file(f"{BF16}/model-duplex.safetensors")
sw = {k[len("state_head."):]: v for k, v in w_duplex.items() if k.startswith("state_head.")}
state_head = StateHead(2048, 256, 2, 4, classes=8, flag_history=False,
                       since_stop=True, since_bc=True).eval()
state_head.load_state_dict(sw, strict=True)
print("E75 STATE HEAD LOADED", len(sw), flush=True)

# 3. Real mel input (128 bands x 403 frames, float32)
mel = torch.from_numpy(np.fromfile("/home/ycg/edgein/out/mel_voice0.bin", np.float32).reshape(1, 128, 403))
slots = len(state_head.pos) - 1          # 48
vpc = cfg["duplex_config"]["acoustic"]["vectors_per_chunk"]   # 6
chunk_count = slots // vpc               # 8
chunk_frames = mel.shape[-1] // chunk_count                    # 50 (400 frames used)
chunks = mel[:, :, :chunk_count * chunk_frames].reshape(1, 128, chunk_count, chunk_frames) \
            .transpose(1, 2).reshape(chunk_count, 128, chunk_frames).contiguous()
cu_seqlens = torch.arange(0, (1 + 1) * slots, slots, dtype=torch.int32)
valid = torch.arange(slots, dtype=torch.long)
with torch.no_grad():
    hidden = tower(input_features=mel,
                   feature_lens=torch.full((1,), mel.shape[-1], dtype=torch.long),
                   padded_feature=chunks,
                   chunk_lengths=torch.full((chunk_count,), chunk_frames, dtype=torch.long),
                   valid_indices=valid, cu_seqlens=cu_seqlens).last_hidden_state
    vectors = align(hidden).reshape(1, slots, 2048)
    print("E75 AUDIO VECTORS", tuple(vectors.shape), "norm", float(vectors.norm()), flush=True)
    rows = state_head(vectors, torch.tensor([0]), since=torch.tensor([0]), since_bc=torch.tensor([5]))
    probs6 = rows[0, :6].softmax(-1)
    backchannel = torch.sigmoid(rows[0, 6]); english = torch.sigmoid(rows[0, 7])
    print("E75 ACOUSTIC probs6:", probs6.numpy().round(4),
          "backchannel", round(float(backchannel), 4), "english", round(float(english), 4), flush=True)
    acoustic = (*probs6.tolist(), float(backchannel), float(english))

# 4. DecisionHead with real acoustic state + E6 hidden states
head = DecisionHead(2 * 2048, DecisionArchitecture(**dc["architecture"]), len(acoustic)).eval()
head.load_state_dict(load_file(f"{BF16}/decision.safetensors"), strict=True)
e6_layers = [0, 8, 10, 12, 16, 23]
idx = [e6_layers.index(l) for l in dc["architecture"]["layers"]]
feat = np.fromfile("/home/ycg/edgein/e6_feat.bin", np.float32).reshape(-1, 6, 2048)
steps = [feat[min(t, len(feat)-1), idx] for t in range(3)]
h = torch.tensor(np.stack(steps, axis=0).reshape(1, 3, 3, 2048), dtype=torch.float32)
pf = position_features(h)
state = torch.tensor([[*acoustic, 4.0, 3.0]], dtype=torch.float32)
for playing in [0, 1]:
    mode = torch.tensor([playing], dtype=torch.long)
    with torch.no_grad():
        lg = head(pf, state, mode); pr = head.probabilities(pf, state, mode)
    print(f"E75 DECISION playback={playing} logits={lg.numpy().round(6)} probs={pr.numpy().round(6)} "
          f"action={choose_action(pr[0].numpy(), playing=bool(playing))}", flush=True)
np.array(state.reshape(-1), np.float32).tofile(f"{OUT}/e75_state.bin")
print("E75-OK", flush=True)
