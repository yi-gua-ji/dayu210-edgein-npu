"""E8.1: minimal PyTorch native speech reference on chunge (RTX 4090).

Loads Talker + EdgeInstantCodecDecoder strictly from model-duplex.safetensors,
drives Talker with real 3-layer Thinker hidden features (0/16/23 -> 6144 dims),
generates RVQ code frames and decodes streaming PCM via CodecStream.
"""
import json, sys, time, os
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = "/home/ycg/edgein"
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/bf16")
from talker_edgeinstant import Talker, GROUPS, sample_token
from codec_edgeinstant import EdgeInstantCodecDecoder
from codec_stream import CodecStream

CFG = json.load(open(ROOT + "/bf16/config.json"))
TC = CFG["talker_config"]
NFRAMES = int(os.environ.get("E81_FRAMES", "16"))
SEED = int(os.environ.get("E81_SEED", "42"))

torch.manual_seed(SEED)
gen = torch.Generator(device="cuda").manual_seed(SEED)

t0 = time.perf_counter()
talker = Talker(TC).eval()
codec = EdgeInstantCodecDecoder(CFG["codec_config"]).eval()
stored = load_file(ROOT + "/bf16/model-duplex.safetensors")
def dequant(sd):
    scales = {k[:-len(".int8_scale")]: v.float() for k, v in sd.items() if k.endswith(".int8_scale")}
    out = {}
    for k, v in sd.items():
        if k.endswith(".int8_scale"):
            continue
        if k in scales:
            s = scales[k]
            assert s.numel() == v.shape[0], (k, tuple(s.shape), tuple(v.shape))
            out[k] = (v.float() * s.reshape(-1, *([1] * (v.ndim - 1)))).to(torch.bfloat16)
        else:
            out[k] = v
    return out, len(scales)

tw, ns_t = dequant({k[len("talker."):]: v for k, v in stored.items() if k.startswith("talker.")})
cw, ns_c = dequant({k[len("codec."):]: v for k, v in stored.items() if k.startswith("codec.")})
mt, mc = talker.load_state_dict(tw, strict=True), codec.load_state_dict(cw, strict=True)
talker.cuda().to(torch.bfloat16)
codec.cuda().to(torch.bfloat16)
print(f"E81 LOAD OK talker={len(tw)}(dequant={ns_t}) codec={len(cw)}(dequant={ns_c}) "
      f"missing={mt.missing_keys} unexpected={mc.unexpected_keys}", flush=True)

# Real Thinker hidden features from E6 dump: layers [0,8,10,12,16,23] -> take 0,16,23
feat = np.fromfile(ROOT + "/e6_feat.bin", np.float32).reshape(-1, 6, 2048)[0]
text_feat = torch.tensor(np.concatenate([feat[0], feat[4], feat[5]]), device="cuda", dtype=torch.bfloat16)[None]
print("E81 FEAT", tuple(text_feat.shape), "norm", float(text_feat.float().norm()), flush=True)

stream = CodecStream(codec)
cache = None
prev_codes = None
codes_seq = []
first_frame_ms = None
t_gen = time.perf_counter()
with torch.inference_mode():
    for i in range(NFRAMES):
        text = talker.text_embedding.proj(text_feat).unsqueeze(1)
        if cache is None:
            inputs = torch.cat((talker.prefix, talker.codec_bos.view(1, 1, -1) + text), dim=1)
        else:
            inputs = talker.history_features(prev_codes)[:, None] + text
        if i < 3:
            print("E81 IN", i, tuple(inputs.shape), "cache", None if cache is None else cache.get_seq_length(), flush=True)
        out = talker.backbone(inputs_embeds=inputs, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        hidden = out.last_hidden_state[:, -1]
        logits = torch.cat((talker.q0_head(hidden), talker.codec_eos_head(hidden)), dim=-1).float()
        logits[:, talker.eos_class] = -torch.inf
        q0 = sample_token(logits, do_sample=True, top_k=TC["top_k"], temperature=TC["temperature"])
        q0 = q0[:1]
        with torch.no_grad():
            q0 = torch.multinomial(
                (logits[:, :talker.codebook_size] / TC["temperature"]).softmax(-1), 1, generator=gen
            ).flatten()
        codes = talker.residual_predictor.generate(hidden, q0)
        prev_codes = codes
        codes_seq.append(codes[0].cpu().numpy().copy())
        if first_frame_ms is None:
            first_frame_ms = (time.perf_counter() - t_gen) * 1000
        if (i + 1) % 8 == 0 or i == 0:
            print(f"E81 FRAME {i:2d} codes={codes[:8].tolist()} first_ms={first_frame_ms:.1f}", flush=True)

gen_ms = (time.perf_counter() - t_gen) * 1000
codes_np = np.stack(codes_seq)[None]  # [1, NFRAMES, 16]
pcm_parts = []
t_dec = time.perf_counter()
with torch.inference_mode():
    for i in range(NFRAMES):
        pcm_parts.append(stream._step(torch.tensor(codes_np[:, i:i+1], device="cuda", dtype=torch.long)).cpu().numpy())
dec_ms = (time.perf_counter() - t_dec) * 1000
pcm = np.concatenate(pcm_parts)
audio_s = len(pcm) / codec.sample_rate
wav = (np.clip(pcm, -1, 1) * 32767).astype(np.int16)
wav.tofile(ROOT + "/out/e81_pcm_s16.bin")
codes_np.tofile(ROOT + "/out/e81_codes.bin")
print(f"E81 DONE frames={NFRAMES} samples={len(pcm)} audio_s={audio_s:.3f} "
      f"gen_ms={gen_ms:.1f} first_frame_ms={first_frame_ms:.1f} dec_ms={dec_ms:.1f} "
      f"RTF={(gen_ms + dec_ms) / 1000 / audio_s:.3f} "
      f"pcm_peak={np.abs(pcm).max():.4f} pcm_rms={np.sqrt((pcm*pcm).mean()):.4f} "
      f"load_ms={(t_gen - t0)*1000:.1f}", flush=True)
