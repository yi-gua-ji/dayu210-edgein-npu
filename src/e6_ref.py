"""E6: PyTorch FP32 single-token reference for intermediate hidden states [0,8,10,12,16,23]."""
import sys, json, torch, numpy as np
import torch.nn.functional as F
from types import SimpleNamespace
from safetensors import safe_open
sys.path.insert(0, "/home/ycg/edgein")
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet, Qwen3_5Attention, Qwen3_5MLP, Qwen3_5RMSNorm)

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
PREFIX = "thinker.model.language_model."
c = json.load(open("/home/ycg/edgein/bf16/config.json"))["thinker_config"]["text_config"]
M = 1
gdn_cfg = SimpleNamespace(**{
    "hidden_size": c["hidden_size"], "linear_num_value_heads": c["linear_num_value_heads"],
    "linear_num_key_heads": c["linear_num_key_heads"], "linear_key_head_dim": c["linear_key_head_dim"],
    "linear_value_head_dim": c["linear_value_head_dim"], "linear_conv_kernel_dim": c["linear_conv_kernel_dim"],
    "hidden_act": "silu", "rms_norm_eps": c["rms_norm_eps"], "dtype": None,
})
attn_cfg = SimpleNamespace(**{
    "hidden_size": c["hidden_size"], "num_attention_heads": c["num_attention_heads"],
    "num_key_value_heads": c["num_key_value_heads"], "head_dim": c["head_dim"],
    "attention_bias": False, "attention_dropout": 0.0, "rms_norm_eps": c["rms_norm_eps"],
    "rope_parameters": c["rope_parameters"], "max_position_embeddings": c["max_position_embeddings"],
    "_attn_implementation": "eager", "intermediate_size": c["intermediate_size"],
    "hidden_act": "silu", "layer_types": c["layer_types"],
})
LAYERS = [0, 8, 10, 12, 16, 23]
D = gdn_cfg.linear_value_head_dim
H = gdn_cfg.linear_num_value_heads

def make_ln(f, p, suffix):
    ln = Qwen3_5RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"]).eval()
    ln.weight.data.copy_(f.get_tensor(p + suffix).float())
    return ln

with safe_open(BF16, framework="pt", device="cpu") as f:
    x = f.get_tensor(PREFIX + "embed_tokens.weight")[100:101].float().unsqueeze(0)
    state = {}
    for i, ltype in enumerate(c["layer_types"]):
        p = f"{PREFIX}layers.{i}."
        ln1 = make_ln(f, p, "input_layernorm.weight")
        ln2 = make_ln(f, p, "post_attention_layernorm.weight")
        mlp = Qwen3_5MLP(attn_cfg, c["intermediate_size"]).eval()
        mlp.load_state_dict({k[len(p+"mlp."):]: f.get_tensor(k).float()
                             for k in f.keys() if k.startswith(p+"mlp.")}, strict=True)
        h = ln1(x)
        if ltype == "linear_attention":
            gdn = Qwen3_5GatedDeltaNet(gdn_cfg, i).eval()
            gdn.load_state_dict({k[len(p+"linear_attn."):]: f.get_tensor(k).float()
                                 for k in f.keys() if k.startswith(p+"linear_attn.")}, strict=True)
            qkv_raw = gdn.in_proj_qkv(h).transpose(1, 2)
            b = gdn.in_proj_b(h); a = gdn.in_proj_a(h)
            z = gdn.in_proj_z(h).reshape(1, M, -1, D)
            mq = F.silu(gdn.conv1d(qkv_raw)[:, :, :M]).transpose(1, 2)
            q, k, v = torch.split(mq, [H*D, H*D, H*D], dim=-1)
            q = q.reshape(1, M, H, D); k = k.reshape(1, M, H, D); v = v.reshape(1, M, H, D)
            qq = q * ((D**-0.5) / (q.norm(dim=-1, keepdim=True) + 1e-6))
            kk = k * (1.0 / (k.norm(dim=-1, keepdim=True) + 1e-6))
            beta = b.sigmoid()
            ed = (-gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias)).exp()
            S = torch.zeros(H, D, D)
            core = torch.zeros(1, M, H, D)
            for t in range(M):
                for hh in range(H):
                    Sh = S[hh]; kt = kk[0,t,hh]; vt = v[0,t,hh]; q0 = qq[0,t,hh]
                    vpred = ed[0,t,hh] * (kt @ Sh)
                    vnew = beta[0,t,hh] * (vt - vpred)
                    Sh = ed[0,t,hh] * Sh + torch.outer(kt, vnew)
                    S[hh] = Sh
                    core[0,t,hh] = q0 @ Sh
            normed = gdn.norm(core.reshape(-1, D), z.reshape(-1, D)).reshape(1, M, -1)
            x1 = x + gdn.out_proj(normed)
        else:
            attn = Qwen3_5Attention(attn_cfg, i).eval()
            attn.load_state_dict({k[len(p+"self_attn."):]: f.get_tensor(k).float()
                                  for k in f.keys() if k.startswith(p+"self_attn.")}, strict=True)
            q_raw = attn.q_proj(h).view(1, M, -1, c["head_dim"] * 2)
            q, gate = torch.chunk(q_raw, 2, dim=-1)
            gate = gate.reshape(1, M, -1)
            q = attn.q_norm(q.transpose(1, 2))
            k = attn.k_norm(attn.k_proj(h).view(1, M, -1, c["head_dim"]).transpose(1, 2))
            v = attn.v_proj(h).view(1, M, -1, c["head_dim"]).transpose(1, 2)
            # T=1 causal attention: softmax over single key = 1, pos=0 RoPE = identity
            v_exp = v.repeat_interleave(c["num_attention_heads"] // c["num_key_value_heads"], dim=2)
            ao = v_exp.reshape(1, M, -1) * torch.sigmoid(gate)
            x1 = x + attn.o_proj(ao)
        h2 = ln2(x1)
        x = x1 + mlp.down_proj(F.silu(mlp.gate_proj(h2)) * mlp.up_proj(h2))
        if i in LAYERS:
            state[i] = x.reshape(-1).detach().numpy()

board = torch.from_numpy(np.fromfile("/home/ycg/edgein/e6_feat.bin", dtype=np.float32).reshape(2, 6, 2048))
for s, i in enumerate(LAYERS):
    ref = torch.from_numpy(state[i])
    got = board[0, s]
    cos = float(ref @ got / (ref.norm() * got.norm()))
    print(f"layer={i:2d}  cos={cos:.6f}  ref_norm={ref.norm().item():.4f}  board_norm={got.norm().item():.4f}")
