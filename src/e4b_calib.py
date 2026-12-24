"""E4b: full 24-layer Thinker calibration + reference dump (PyTorch float32).

Runs 8 x 64-token slices through all 24 layers (18 linear_attention + 6 full_attention)
and stores real intermediate activations for W8A8 subgraph quantization, plus per-layer
reference outputs and CPU-op weights for the custom C runtime.
"""
import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from types import SimpleNamespace
sys.path.insert(0, "/home/ycg/edgein")
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet, Qwen3_5Attention, Qwen3_5MLP, Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding, apply_rotary_pos_emb, eager_attention_forward,
)

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/ycg/edgein/e4b-runtime"
M = int(sys.argv[1]) if len(sys.argv) > 1 else 64
NS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
PREFIX = "thinker.model.language_model."
os.makedirs(OUT, exist_ok=True)
cfg = json.load(open("/home/ycg/edgein/bf16/config.json"))
t = cfg["thinker_config"]["text_config"]
LAYERS = t["layer_types"]
assert len(LAYERS) == 24

gdn_cfg = SimpleNamespace(**{
    "hidden_size": t["hidden_size"],
    "linear_num_value_heads": t["linear_num_value_heads"],
    "linear_num_key_heads": t["linear_num_key_heads"],
    "linear_key_head_dim": t["linear_key_head_dim"],
    "linear_value_head_dim": t["linear_value_head_dim"],
    "linear_conv_kernel_dim": t["linear_conv_kernel_dim"],
    "hidden_act": "silu", "rms_norm_eps": t["rms_norm_eps"], "dtype": None,
})
attn_cfg = SimpleNamespace(**{
    "hidden_size": t["hidden_size"],
    "num_attention_heads": t["num_attention_heads"],
    "num_key_value_heads": t["num_key_value_heads"],
    "head_dim": t["head_dim"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "rms_norm_eps": t["rms_norm_eps"],
    "rope_parameters": t["rope_parameters"],
    "max_position_embeddings": t["max_position_embeddings"],
    "_attn_implementation": "eager",
    "intermediate_size": t["intermediate_size"],
    "hidden_act": "silu",
    "layer_types": t["layer_types"],
})
rope = Qwen3_5TextRotaryEmbedding(attn_cfg).eval()
MASK = torch.zeros(M, M)
MASK[torch.triu(torch.ones(M, M, dtype=torch.bool), diagonal=1)] = torch.finfo(torch.float32).min
POS = torch.arange(M).unsqueeze(0)


def dump(tag, tsr):
    np.array(tsr.detach().float().reshape(-1).numpy(), dtype=np.float32).tofile(f"{OUT}/{tag}.bin")


def make_ln(f, p, suffix):
    ln = Qwen3_5RMSNorm(t["hidden_size"], eps=t["rms_norm_eps"]).eval()
    ln.weight.data.copy_(f.get_tensor(p + suffix).float())
    return ln


def build_layer(f, i, ltype):
    p = f"{PREFIX}layers.{i}."
    ln1 = make_ln(f, p, "input_layernorm.weight")
    ln2 = make_ln(f, p, "post_attention_layernorm.weight")
    mlp = Qwen3_5MLP(attn_cfg, t["intermediate_size"]).eval()
    mlp.load_state_dict({k[len(p + "mlp."):]: f.get_tensor(k).float()
                         for k in f.keys() if k.startswith(p + "mlp.")}, strict=True)
    if ltype == "linear_attention":
        gdn = Qwen3_5GatedDeltaNet(gdn_cfg, i).eval()
        gdn.load_state_dict({k[len(p + "linear_attn."):]: f.get_tensor(k).float()
                             for k in f.keys() if k.startswith(p + "linear_attn.")}, strict=True)
        dump(f"L{i:02d}_w_in_ln", ln1.weight)
        dump(f"L{i:02d}_w_post_ln", ln2.weight)
        dump(f"L{i:02d}_w_gdn_norm", gdn.norm.weight)
        dump(f"L{i:02d}_w_A_log", gdn.A_log)
        dump(f"L{i:02d}_w_dt_bias", gdn.dt_bias)
        dump(f"L{i:02d}_w_conv1d", gdn.conv1d.weight.squeeze(1))
        return ("linear", ln1, ln2, mlp, gdn, None)
    else:
        attn = Qwen3_5Attention(attn_cfg, i).eval()
        attn.load_state_dict({k[len(p + "self_attn."):]: f.get_tensor(k).float()
                              for k in f.keys() if k.startswith(p + "self_attn.")}, strict=True)
        dump(f"L{i:02d}_w_in_ln", ln1.weight)
        dump(f"L{i:02d}_w_post_ln", ln2.weight)
        dump(f"L{i:02d}_w_q_norm", attn.q_norm.weight)
        dump(f"L{i:02d}_w_k_norm", attn.k_norm.weight)
        return ("full", ln1, ln2, mlp, None, attn)


def run_linear(x, ln1, ln2, mlp, gdn):
    xx = x.unsqueeze(0)
    h = ln1(xx)
    mixed = gdn.in_proj_qkv(h).transpose(1, 2)
    z = gdn.in_proj_z(h).reshape(1, M, -1, 128)
    b = gdn.in_proj_b(h)
    a = gdn.in_proj_a(h)
    mq = F.silu(gdn.conv1d(mixed)[:, :, :M]).transpose(1, 2)
    q, k, v = torch.split(mq, [2048, 2048, 2048], dim=-1)
    q = q.reshape(1, M, 16, 128); k = k.reshape(1, M, 16, 128); v = v.reshape(1, M, 16, 128)
    core_pre, _ = gdn.chunk_gated_delta_rule(
        q, k, v, beta=b.sigmoid(),
        g=-gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias),
        use_qk_l2norm_in_kernel=True)
    normed = gdn.norm(core_pre.reshape(-1, 128), z.reshape(-1, 128)).reshape(1, M, -1)
    x1 = xx + gdn.out_proj(normed)
    h2 = ln2(x1)
    gate = mlp.gate_proj(h2)
    up = mlp.up_proj(h2)
    act = F.silu(gate) * up
    out = x1 + mlp.down_proj(act)
    return dict(in_qkv=h, in_out=normed, in_up=h2, in_down=act, out=out)


def run_full(x, ln1, ln2, mlp, attn):
    xx = x.unsqueeze(0)
    h = ln1(xx)
    q_raw = attn.q_proj(h).view(1, M, -1, t["head_dim"] * 2)
    q, gate = torch.chunk(q_raw, 2, dim=-1)
    q = q.transpose(1, 2)
    gate = gate.reshape(1, M, -1)
    k = attn.k_norm(attn.k_proj(h).view(1, M, -1, t["head_dim"]).transpose(1, 2))
    q = attn.q_norm(q)
    v = attn.v_proj(h).view(1, M, -1, t["head_dim"]).transpose(1, 2)
    cos, sin = rope(xx, POS)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    ao, _ = eager_attention_forward(attn, q, k, v, MASK, attn.scaling)
    ao = ao.reshape(1, M, -1).contiguous()
    ao_g = ao * torch.sigmoid(gate)
    x1 = xx + attn.o_proj(ao_g)
    h2 = ln2(x1)
    gate_m = mlp.gate_proj(h2)
    up_m = mlp.up_proj(h2)
    act = F.silu(gate_m) * up_m
    out = x1 + mlp.down_proj(act)
    return dict(in_qkv=h, in_out=ao_g, in_up=h2, in_down=act, out=out)


# Calibration buffers: {layer_i: {tag: [np.array, ...]}}
cal = {i: {"qkv": [], "o": [], "mlp_up": [], "mlp_down": []} for i in range(24)}
manifest = {"layers": [], "M": M, "NS": NS, "hidden": t["hidden_size"], "ffn": t["intermediate_size"]}

with safe_open(BF16, framework="pt", device="cpu") as f:
    embed = f.get_tensor(PREFIX + "embed_tokens.weight").float()
    final_ln = make_ln(f, PREFIX, "norm.weight")
    dump("w_final_norm", final_ln.weight)
    dump("in_x", embed[100:100 + M])

    with torch.no_grad():
        for s in range(NS):
            x = embed[100 + s * M:100 + (s + 1) * M]
            for i, ltype in enumerate(LAYERS):
                kind, ln1, ln2, mlp, gdn, attn = build_layer(f, i, ltype)
                r = run_linear(x, ln1, ln2, mlp, gdn) if kind == "linear" else run_full(x, ln1, ln2, mlp, attn)
                cal[i]["qkv"].append(r["in_qkv"][0].numpy())
                cal[i]["o"].append(r["in_out"][0].numpy())
                cal[i]["mlp_up"].append(r["in_up"][0].numpy())
                cal[i]["mlp_down"].append(r["in_down"][0].numpy())
                if s == 0:
                    dump(f"L{i:02d}_ref_out", r["out"][0])
                    manifest["layers"].append({"i": i, "type": kind})
                x = r["out"][0]
                del kind, ln1, ln2, mlp, gdn, attn, r
            if s == 0:
                dump("ref_final", final_ln(x.unsqueeze(0))[0])
                print("ref_final norm", float(torch.linalg.norm(final_ln(x.unsqueeze(0)))), flush=True)
            print(f"CALIB sample {s+1}/{NS} done", flush=True)

    # Save calibration .npy (concatenated over samples)
    for i in range(24):
        for tag, arrs in cal[i].items():
            d = f"{OUT}/cal_L{i:02d}_{tag}"
            os.makedirs(d, exist_ok=True)
            lines = []
            for s, arr in enumerate(arrs):
                fp = f"{d}/c{s}.npy"
                np.save(fp, arr.astype(np.float32))
                lines.append(fp)
            open(f"{d}/dataset.txt", "w").write("\n".join(lines) + "\n")
        print(f"CALIB saved L{i:02d}", flush=True)

json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)
print("E4B-CALIB-DONE", flush=True)
