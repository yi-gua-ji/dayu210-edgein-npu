"""E7.2: generate 256-token layer-0 GDN microbenchmark inputs and PyTorch reference."""
import os, sys, json, numpy as np, torch
import torch.nn.functional as F
from types import SimpleNamespace
from safetensors import safe_open
sys.path.insert(0, "/home/ycg/edgein")
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet, Qwen3_5RMSNorm, torch_chunk_gated_delta_rule)

OUT = "/home/ycg/edgein/e72_data"
os.makedirs(OUT, exist_ok=True)
M = 256
t = json.load(open("/home/ycg/edgein/bf16/config.json"))["thinker_config"]["text_config"]
gdn_cfg = SimpleNamespace(**{
    "hidden_size": t["hidden_size"], "linear_num_value_heads": t["linear_num_value_heads"],
    "linear_num_key_heads": t["linear_num_key_heads"], "linear_key_head_dim": t["linear_key_head_dim"],
    "linear_value_head_dim": t["linear_value_head_dim"], "linear_conv_kernel_dim": t["linear_conv_kernel_dim"],
    "hidden_act": "silu", "rms_norm_eps": t["rms_norm_eps"], "dtype": None})
P = "thinker.model.language_model.layers.0."
with safe_open("/home/ycg/edgein/bf16/model-lm-0.safetensors", framework="pt", device="cpu") as f:
    sd = {k[len(P + "linear_attn."):]: f.get_tensor(k).float()
          for k in f.keys() if k.startswith(P + "linear_attn.")}
    ln1 = Qwen3_5RMSNorm(t["hidden_size"], eps=t["rms_norm_eps"]).eval()
    ln1.weight.data.copy_(f.get_tensor(P + "input_layernorm.weight").float())
gdn = Qwen3_5GatedDeltaNet(gdn_cfg, 0).eval()
gdn.load_state_dict(sd, strict=True)
x = torch.from_numpy(np.fromfile("/home/ycg/edgein/e4b-runtime-m256/in_x.bin", np.float32).reshape(1, M, 2048))
with torch.no_grad():
    h = ln1(x)
    qkv_raw = gdn.in_proj_qkv(h).transpose(1, 2)
    z = gdn.in_proj_z(h).reshape(1, M, -1, 128)
    b = gdn.in_proj_b(h)
    a = gdn.in_proj_a(h)
    mq = F.silu(gdn.conv1d(qkv_raw)[:, :, :M]).transpose(1, 2)
    q, k, v = torch.split(mq, [2048, 2048, 2048], dim=-1)
    q = q.reshape(1, M, 16, 128); k = k.reshape(1, M, 16, 128); v = v.reshape(1, M, 16, 128)
    core, state = torch_chunk_gated_delta_rule(
        q, k, v, beta=b.sigmoid(),
        g=-gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias),
        initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    normed = gdn.norm(core.reshape(-1, 128), z.reshape(-1, 128)).reshape(1, M, -1)
    for name, arr in [("qkv_raw", qkv_raw.transpose(1, 2).reshape(-1)), ("z", z.reshape(-1)),
                      ("a", a.reshape(-1)), ("b", b.reshape(-1)),
                      ("ref_normed", normed.reshape(-1)), ("ref_state", state.reshape(-1))]:
        np.array(arr.numpy(), np.float32).tofile(f"{OUT}/{name}.bin")
    print("E72-DATA-OK", {k: int(v.numel()) for k, v in
          [("qkv_raw", qkv_raw), ("z", z), ("a", a), ("b", b), ("ref_normed", normed), ("ref_state", state)]})
    print("ref_normed norm", float(normed.norm()), "ref_state norm", float(state.norm()))
