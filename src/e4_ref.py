"""E4: generate full layer-0 (linear_attention) reference from PyTorch."""
import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
sys.path.insert(0, "/home/ycg/edgein")
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5RMSNorm

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
OUT = "/home/ycg/edgein/e4-runtime"
os.makedirs(OUT, exist_ok=True)
P = "thinker.model.language_model.layers.0."
M = 64

cfg = json.load(open("/home/ycg/edgein/bf16/config.json"))
tcfg = cfg["thinker_config"]["text_config"]

with safe_open(BF16, framework="pt", device="cpu") as f:
    x = f.get_tensor("thinker.model.language_model.embed_tokens.weight")[100:100 + M].float()
    w_in_ln = f.get_tensor(P + "input_layernorm.weight").float()
    w_post_ln = f.get_tensor(P + "post_attention_layernorm.weight").float()
    sd = {k[len(P + "linear_attn."):]: f.get_tensor(k).float()
          for k in f.keys() if k.startswith(P + "linear_attn.")}
    mlp_w = {k: f.get_tensor(k).float() for k in f.keys()
             if k.startswith(P + "mlp.") and k.endswith(".weight")}

from types import SimpleNamespace
gdn_cfg = SimpleNamespace(**{
    "hidden_size": tcfg["hidden_size"],
    "linear_num_value_heads": tcfg["linear_num_value_heads"],
    "linear_num_key_heads": tcfg["linear_num_key_heads"],
    "linear_key_head_dim": tcfg["linear_key_head_dim"],
    "linear_value_head_dim": tcfg["linear_value_head_dim"],
    "linear_conv_kernel_dim": tcfg["linear_conv_kernel_dim"],
    "hidden_act": "silu",
    "rms_norm_eps": tcfg["rms_norm_eps"],
    "dtype": None,
})
gdn = Qwen3_5GatedDeltaNet(gdn_cfg, 0).eval()
gdn.load_state_dict(sd, strict=True)
ln1 = Qwen3_5RMSNorm(tcfg["hidden_size"], eps=tcfg["rms_norm_eps"]).eval()
ln1.weight.data.copy_(w_in_ln)
ln2 = Qwen3_5RMSNorm(tcfg["hidden_size"], eps=tcfg["rms_norm_eps"]).eval()
ln2.weight.data.copy_(w_post_ln)

with torch.no_grad():
    xx = x.unsqueeze(0)
    h = ln1(xx)
    attn = gdn(h)
    x1 = xx + attn
    h2 = ln2(x1)
    gate = F.linear(h2, mlp_w[P + "mlp.gate_proj.weight"])
    up = F.linear(h2, mlp_w[P + "mlp.up_proj.weight"])
    mlp = F.linear(F.silu(gate) * up, mlp_w[P + "mlp.down_proj.weight"])
    out = x1 + mlp

def dump(tag, t):
    np.array(t.detach().float().reshape(-1).numpy(), dtype=np.float32).tofile(f"{OUT}/{tag}.bin")

dump("in_x", x)
dump("w_in_ln", w_in_ln)
dump("w_post_ln", w_post_ln)
dump("ref_layer_out", out[0])
dump("ref_x1", x1[0])
dump("ref_h", h[0])
dump("ref_h2", h2[0])
with torch.no_grad():
    dump("ref_a", gdn.in_proj_a(h)[0])
    dump("ref_b", gdn.in_proj_b(h)[0])
    dump("ref_qkv", gdn.in_proj_qkv(h)[0])
    dump("ref_z", gdn.in_proj_z(h)[0])
    mixed = gdn.in_proj_qkv(h).transpose(1, 2)
    zz = gdn.in_proj_z(h).reshape(1, M, -1, 128)
    aa = gdn.in_proj_a(h); bb = gdn.in_proj_b(h)
    mq = torch.nn.functional.silu(gdn.conv1d(mixed)[:, :, :M]).transpose(1, 2)
    q, k, v = torch.split(mq, [2048, 2048, 2048], dim=-1)
    q = q.reshape(1, M, 16, 128); k = k.reshape(1, M, 16, 128); v = v.reshape(1, M, 16, 128)
    cp, _ = gdn.chunk_gated_delta_rule(q, k, v, beta=bb.sigmoid(),
             g=-gdn.A_log.float().exp() * torch.nn.functional.softplus(aa.float() + gdn.dt_bias),
             use_qk_l2norm_in_kernel=True)
    dump("ref_normed", gdn.norm(cp.reshape(-1, 128), zz.reshape(-1, 128)).reshape(1, M, -1)[0])
print("E4 ref_layer_out norm", float(torch.linalg.norm(out)), flush=True)
