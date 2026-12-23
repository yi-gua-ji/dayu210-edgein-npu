"""E3: generate GatedDeltaNet layer-0 reference activations and output from PyTorch."""
import json
import os
import sys
import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, "/home/ycg/edgein")
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5RMSNormGated

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
OUT = "/home/ycg/edgein/e3-runtime"
os.makedirs(OUT, exist_ok=True)
P = "thinker.model.language_model.layers.0.linear_attn."
M = 64

cfg = json.load(open("/home/ycg/edgein/bf16/config.json"))
tcfg = cfg["thinker_config"]["text_config"]
from types import SimpleNamespace
gdn_cfg = SimpleNamespace(**{
    "hidden_size": tcfg["hidden_size"],
    "linear_num_value_heads": tcfg["linear_num_value_heads"],
    "linear_num_key_heads": tcfg["linear_num_key_heads"],
    "linear_key_head_dim": tcfg["linear_key_head_dim"],
    "linear_value_head_dim": tcfg["linear_value_head_dim"],
    "linear_conv_kernel_dim": tcfg["linear_conv_kernel_dim"],
    "layer_idx": 0,
    "hidden_act": "silu",
    "rms_norm_eps": tcfg["rms_norm_eps"],
    "dtype": None,
    "intermediate_size": tcfg["intermediate_size"],
})
print("gdn cfg:", vars(gdn_cfg), flush=True)

with safe_open(BF16, framework="pt", device="cpu") as f:
    x = f.get_tensor("thinker.model.language_model.embed_tokens.weight")[100:100 + M].float()
    sd = {k[len(P):]: f.get_tensor(k).float() for k in f.keys() if k.startswith(P)}
    norm_w = f.get_tensor("thinker.model.language_model.layers.0.linear_attn.norm.weight").float()

gdn = Qwen3_5GatedDeltaNet(gdn_cfg, 0).eval()
missing, unexpected = gdn.load_state_dict(sd, strict=False)
print("load_state_dict missing=", missing, "unexpected=", unexpected, flush=True)
print("causal_conv1d_fn=", gdn.causal_conv1d_fn, "chunk_gdn=", gdn.chunk_gated_delta_rule, flush=True)

with torch.no_grad():
    xx = x.unsqueeze(0)
    qkv = gdn.in_proj_qkv(xx)[0]
    z = gdn.in_proj_z(xx)[0].reshape(M, -1, gdn_cfg.linear_value_head_dim)
    b = gdn.in_proj_b(xx)[0]
    a = gdn.in_proj_a(xx)[0]
    out = gdn(xx)[0]

def dump(tag, t):
    np.array(t.detach().float().reshape(-1).numpy(), dtype=np.float32).tofile(f"{OUT}/{tag}.bin")

dump("in_qkv", qkv)
dump("in_z", z)
dump("in_b", b)
dump("in_a", a)
dump("w_conv", gdn.conv1d.weight.squeeze(1))
dump("w_A_log", gdn.A_log)
dump("w_dt_bias", gdn.dt_bias)
dump("w_norm", norm_w)
# E3 reference = output of RMSNormGated, BEFORE out_proj (which belongs to E4)
with torch.no_grad():
    mixed_qkv = gdn.in_proj_qkv(xx).transpose(1, 2)
    zz = gdn.in_proj_z(xx).reshape(1, M, -1, gdn_cfg.linear_value_head_dim)
    bb = gdn.in_proj_b(xx)
    aa = gdn.in_proj_a(xx)
    mq = torch.nn.functional.silu(gdn.conv1d(mixed_qkv)[:, :, :M]).transpose(1, 2)
    q, k, v = torch.split(mq, [2048, 2048, 2048], dim=-1)
    q = q.reshape(1, M, 16, 128); k = k.reshape(1, M, 16, 128); v = v.reshape(1, M, 16, 128)
    beta = bb.sigmoid()
    g = -gdn.A_log.float().exp() * torch.nn.functional.softplus(aa.float() + gdn.dt_bias)
    core_pre, _ = gdn.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    normed = gdn.norm(core_pre.reshape(-1, 128), zz.reshape(-1, 128)).reshape(1, M, -1)
dump("ref_core", normed)
dump("ref_outproj", out)
print("ref_core(normed) shape", normed.shape, "norm", float(torch.linalg.norm(normed)),
      "outproj norm", float(torch.linalg.norm(out)), flush=True)
