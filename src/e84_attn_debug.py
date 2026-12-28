"""E8.4 debug: exact PyTorch layer-0 attention intermediates for token 9."""
import sys, json, os
import numpy as np
import torch
from safetensors.torch import load_file
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

ROOT = "/home/ycg/edgein"
OUT = ROOT + "/out/e84_layers"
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
with torch.no_grad():
    xf = torch.tensor(np.concatenate([feat[0], feat[4], feat[5]]), device="cuda", dtype=torch.bfloat16)[None]
    text = t.text_embedding.proj(xf).unsqueeze(1)[0, 0]
    x = torch.cat((t.prefix[0], (t.codec_bos + text).unsqueeze(0)), dim=0).unsqueeze(0)
    a = t.backbone.layers[0].self_attn
    xn = t.backbone.layers[0].input_layernorm(x)
    B, L, _ = xn.shape; hs = a.head_dim
    shape = (B, L, -1, hs)
    q = a.q_norm(a.q_proj(xn).view(shape)).transpose(1, 2)
    k = a.k_norm(a.k_proj(xn).view(shape)).transpose(1, 2)
    v = a.v_proj(xn).view(shape).transpose(1, 2)
    cos, sin = t.backbone.rotary_emb(xn, torch.arange(L, device="cuda")[None])
    qr, kr = apply_rotary_pos_emb(q, k, cos, sin)
    nrep = a.config.num_attention_heads // a.config.num_key_value_heads
    att = torch.nn.functional.scaled_dot_product_attention(
        qr, kr.repeat_interleave(nrep, dim=1), v.repeat_interleave(nrep, dim=1),
        is_causal=True, scale=a.scaling)
    att = att.transpose(1, 2).reshape(B, L, -1)
    def dump(name, arr):
        np.array(arr.detach().float().cpu().numpy(), np.float32).tofile(f"{OUT}/{name}.bin")
    dump("q_rope9", qr[0, :, 9].reshape(-1))
    dump("k_rope9", kr[0, :, 9].reshape(-1))
    dump("att9", att[0, 9])
    dump("v9", v[0, :, 9].reshape(-1))
    dump("o9", a.o_proj(att)[0, 9])
    scores = torch.matmul(qr, kr.repeat_interleave(nrep, dim=1).transpose(-1, -2)) * a.scaling
    mask = torch.triu(torch.ones(L, L, device="cuda", dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask[None, None], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    dump("sc0", probs[0, 0, 9])
    dump("sc2", probs[0, 2, 9])
    print("E84 ATTN DBG OK", "cos", cos[0, 9, :6].tolist(), flush=True)
