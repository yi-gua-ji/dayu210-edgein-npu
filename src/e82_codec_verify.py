"""E8.2: compare streaming CodecStream decoding against whole-sequence decoding.

Loads INT8 weights from model-duplex.safetensors with per-channel int8_scale
dequantization (keys must be stripped of the 'codec.' prefix BEFORE matching
scales; forgetting this makes all 62 INT8 weights stay raw integers and both
decoders saturate to +/-1).
Run on chunge: python3 src/e82_codec_verify.py
"""
import sys, json, torch, numpy as np
from safetensors.torch import load_file

ROOT = "/home/ycg/edgein"
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/bf16")
from codec_edgeinstant import EdgeInstantCodecDecoder
from codec_stream import CodecStream

cfg = json.load(open(ROOT + "/bf16/config.json"))
stored = load_file(ROOT + "/bf16/model-duplex.safetensors")
cw_all = {k[len("codec."):]: v for k, v in stored.items() if k.startswith("codec.")}
sc = {k[:-len(".int8_scale")]: v.float() for k, v in cw_all.items() if k.endswith(".int8_scale")}
cw = {}
for k, v in cw_all.items():
    if k.endswith(".int8_scale"):
        continue
    cw[k] = (v.float() * sc[k].reshape(-1, *([1] * (v.ndim - 1)))).to(torch.bfloat16) if k in sc else v
print(f"E82 DEQUANT codec int8 weights={len(sc)}", flush=True)

codec = EdgeInstantCodecDecoder(cfg["codec_config"]).eval()
codec.load_state_dict(cw, strict=True)
codec.cuda().to(torch.bfloat16)
codes = np.fromfile(ROOT + "/out/e81_codes.bin", np.int64).reshape(1, -1, 16)
ct = torch.tensor(codes, device="cuda", dtype=torch.long)
with torch.inference_mode():
    whole = codec(ct)[0].cpu().numpy()
    stream = CodecStream(codec)
    s = np.concatenate([stream._step(ct[:, i:i+1]).cpu().numpy() for i in range(ct.shape[1])])
n = min(len(whole), len(s))
d = np.abs(whole[:n] - s[:n])
cos = float(whole[:n] @ s[:n] / (np.linalg.norm(whole[:n]) * np.linalg.norm(s[:n]) + 1e-30))
print(f"E82 STREAM vs WHOLE frames={ct.shape[1]} n={n} maxdiff={d.max():.6f} "
      f"rms_diff={np.sqrt((d*d).mean()):.6f} cos={cos:.8f}", flush=True)
print(f"whole peak={np.abs(whole).max():.4f} rms={np.sqrt((whole*whole).mean()):.4f}", flush=True)
print(f"stream peak={np.abs(s).max():.4f} rms={np.sqrt((s*s).mean()):.4f}", flush=True)
spf = codec.samples_per_frame
for i in range(0, ct.shape[1], max(1, ct.shape[1] // 8)):
    a, b = whole[i*spf:(i+1)*spf], s[i*spf:(i+1)*spf]
    cf = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    print(f"  frame {i:2d}: rms_diff={np.sqrt(((a-b)**2).mean()):.6f} cos={cf:.6f}", flush=True)
