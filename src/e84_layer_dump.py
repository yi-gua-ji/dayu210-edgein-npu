"""E8.4 debug: dump Talker backbone per-layer hidden state for token 9 (last prefix+bos+text)."""
import sys, json, os
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = "/home/ycg/edgein"
OUT = ROOT + "/out/e84_layers"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/bf16")
from talker_edgeinstant import Talker

cfg = json.load(open(ROOT + "/bf16/config.json"))
stored = load_file(ROOT + "/bf16/model-duplex.safetensors")
tw_all = {k[len("talker."):]: v for k, v in stored.items() if k.startswith("talker.")}
sc = {k[:-len(".int8_scale")]: v.float() for k, v in tw_all.items() if k.endswith(".int8_scale")}
tw = {k: ((v.float() * sc[k].reshape(-1, *([1]*(v.ndim-1)))).to(torch.bfloat16) if k in sc else v)
      for k, v in tw_all.items() if not k.endswith(".int8_scale")}
t = Talker(cfg["talker_config"]).eval(); t.load_state_dict(tw, strict=True); t.cuda().to(torch.bfloat16)
feat = np.fromfile(ROOT + "/e6_feat.bin", np.float32).reshape(-1, 6, 2048)[0]
xf = torch.tensor(np.concatenate([feat[0], feat[4], feat[5]]), device="cuda", dtype=torch.bfloat16)[None]
with torch.no_grad():
    tp = t.text_embedding.proj(xf).unsqueeze(1)
    text = tp[0, 0]
    x = torch.cat((t.prefix[0], (t.codec_bos + text).unsqueeze(0)), dim=0).unsqueeze(0)
print("E84 xf norm", float(xf.float().norm()), "tp norm", float(tp.float().norm()),
      "text norm", float(text.float().norm()), "x9 norm", float(x[0,9].float().norm()),
      "sc", len(sc), "w_norm", float(t.text_embedding.proj.weight.float().norm()), flush=True)
saved = []
def hook(mod, inp, out):
    saved.append(out[0][0, 9].float().cpu().numpy() if isinstance(out, tuple) else out[0, 9].float().cpu().numpy())
hs = [t.backbone.layers[l].register_forward_hook(hook) for l in range(len(t.backbone.layers))]
cap = {}
hs.append(t.backbone.layers[0].input_layernorm.register_forward_hook(
    lambda m, i, o: cap.__setitem__("x_in", i[0][0, 9].float().cpu().numpy())))
hs.append(t.backbone.layers[0].self_attn.register_forward_hook(
    lambda m, i, o: cap.__setitem__("attn", (o[0] if isinstance(o, tuple) else o)[0, 9].float().cpu().numpy())))
hs.append(t.backbone.layers[0].input_layernorm.register_forward_hook(
    lambda m, i, o: cap.__setitem__("xn", o[0, 9].float().cpu().numpy())))
hs.append(t.backbone.layers[0].self_attn.q_norm.register_forward_hook(
    lambda m, i, o: cap.__setitem__("qn", o[0, 9].reshape(-1).detach().float().cpu().numpy())))
hs.append(t.backbone.layers[0].self_attn.k_norm.register_forward_hook(
    lambda m, i, o: cap.__setitem__("kn", o[0, 9].reshape(-1).detach().float().cpu().numpy())))
with torch.inference_mode():
    out = t.backbone(inputs_embeds=x, use_cache=False)
for h in hs: h.remove()
for l, arr in enumerate(saved):
    np.array(arr, np.float32).tofile(f"{OUT}/f0_L{l:02d}.bin")
np.array(cap["x_in"] + cap["attn"], np.float32).tofile(f"{OUT}/f0_A00.bin")
np.array(cap["x_in"], np.float32).tofile(f"{OUT}/f0_X00.bin")
np.array(cap["attn"], np.float32).tofile(f"{OUT}/f0_O00.bin")
np.array(cap["xn"], np.float32).tofile(f"{OUT}/f0_QN00.bin")
np.array(cap["qn"].reshape(-1), np.float32).tofile(f"{OUT}/f0_QK00.bin")
np.array(cap["kn"].reshape(-1), np.float32).tofile(f"{OUT}/f0_KK00.bin")
np.array(out.last_hidden_state[0, 9].float().cpu().numpy(), np.float32).tofile(f"{OUT}/f0_L12.bin")
print("E84 LAYER DUMP OK", len(saved), flush=True)
