"""E8.4: Talker single-step PyTorch reference with per-step intermediate dumps.

Mirrors edgeinstant/runtime/speech.py:advance_talker and provides golden tensors
for the board-side C/W8A8 Talker implementation.
Run on chunge: python3 src/e84_talker_step_ref.py
"""
import sys, json, os
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = "/home/ycg/edgein"
OUT = ROOT + "/out/e84_ref"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/bf16")
from talker_edgeinstant import Talker, GROUPS, sample_token

cfg = json.load(open(ROOT + "/bf16/config.json"))
tc = cfg["talker_config"]
stored = load_file(ROOT + "/bf16/model-duplex.safetensors")
tw_all = {k[len("talker."):]: v for k, v in stored.items() if k.startswith("talker.")}
sc = {k[:-len(".int8_scale")]: v.float() for k, v in tw_all.items() if k.endswith(".int8_scale")}
tw = {}
for k, v in tw_all.items():
    if k.endswith(".int8_scale"):
        continue
    tw[k] = (v.float() * sc[k].reshape(-1, *([1] * (v.ndim - 1)))).to(torch.bfloat16) if k in sc else v

talker = Talker(tc).eval()
talker.load_state_dict(tw, strict=True)
talker.cuda().to(torch.bfloat16)
print(f"E84 LOAD OK talker={len(tw)} dequant={len(sc)}", flush=True)

feat = np.fromfile(ROOT + "/e6_feat.bin", np.float32).reshape(-1, 6, 2048)[0]
text_feat = torch.tensor(np.concatenate([feat[0], feat[4], feat[5]]), device="cuda", dtype=torch.bfloat16)[None]
print("E84 FEAT", tuple(text_feat.shape), "norm", float(text_feat.float().norm()), flush=True)

gen = torch.Generator(device="cuda").manual_seed(42)
cache = None
prev_codes = None
all_codes = []
with torch.inference_mode():
    for i in range(4):
        text = talker.text_embedding.proj(text_feat).unsqueeze(1)
        if cache is None:
            inputs = torch.cat((talker.prefix, talker.codec_bos.view(1, 1, -1) + text), dim=1)
        else:
            inputs = talker.history_features(prev_codes)[:, None] + text
        out = talker.backbone(inputs_embeds=inputs, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        hidden = out.last_hidden_state[:, -1]
        read = talker.read_head(hidden).float().reshape(())
        logits = torch.cat((talker.q0_head(hidden), talker.codec_eos_head(hidden)), dim=-1).float()
        # greedy q0 for deterministic reference
        q0 = logits[:, :talker.codebook_size].argmax(dim=-1)
        codes = talker.residual_predictor.generate(hidden, q0)
        prev_codes = codes
        all_codes.append(codes[0].cpu().numpy().copy())
        def dump(name, t):
            np.array(t.detach().float().cpu().numpy(), dtype=np.float32).tofile(f"{OUT}/f{i}_{name}.bin")
        dump("text", text[0, 0]); dump("inputs", inputs[0])
        dump("hidden", hidden[0]); dump("q0_logits", logits[0, :talker.codebook_size])
        dump("eos_logit", logits[0, talker.codebook_size:])
        dump("history", talker.history_features(prev_codes)[0])
        print(f"E84 FRAME {i} read={float(read):.4f} q0={int(q0[0])} "
              f"codes={codes[:8].tolist()} hidden_norm={float(hidden.float().norm()):.4f}", flush=True)

np.stack(all_codes)[None].astype(np.int64).tofile(OUT + "/codes.bin")
print("E84 DONE", OUT, flush=True)
