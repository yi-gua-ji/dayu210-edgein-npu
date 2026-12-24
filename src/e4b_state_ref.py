"""E4b-M debug: PyTorch layer-0 core_pre per 64-token chunk for state recurrence check."""
import numpy as np, torch, torch.nn.functional as F, json, sys
from safetensors import safe_open
from types import SimpleNamespace
sys.path.insert(0, "/home/ycg/edgein")
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet, Qwen3_5RMSNorm, torch_chunk_gated_delta_rule)
OUT = "/home/ycg/edgein/e4b-runtime-m256"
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
gdn = Qwen3_5GatedDeltaNet(gdn_cfg, 0).eval(); gdn.load_state_dict(sd, strict=True)
x = torch.from_numpy(np.fromfile(f"{OUT}/in_x.bin", np.float32).reshape(1, M, 2048))
with torch.no_grad():
    h = ln1(x)
    mixed = gdn.in_proj_qkv(h).transpose(1, 2)
    z = gdn.in_proj_z(h).reshape(1, M, -1, 128)
    b = gdn.in_proj_b(h); a = gdn.in_proj_a(h)
    mq = F.silu(gdn.conv1d(mixed)[:, :, :M]).transpose(1, 2)
    q, k, v = torch.split(mq, [2048, 2048, 2048], dim=-1)
    q = q.reshape(1, M, 16, 128); k = k.reshape(1, M, 16, 128); v = v.reshape(1, M, 16, 128)
    core, state = torch_chunk_gated_delta_rule(
        q, k, v, beta=b.sigmoid(),
        g=-gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias),
        initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    core = core.reshape(1, M, -1)
    normed = gdn.norm(core.reshape(-1, 128), z.reshape(-1, 128)).reshape(1, M, -1)
    for c in range(4):
        np.array(core[0, c*64:(c+1)*64].numpy(), np.float32).tofile(f"{OUT}/ref_core_c{c}.bin")
        np.array(normed[0, c*64:(c+1)*64].numpy(), np.float32).tofile(f"{OUT}/ref_normed_c{c}.bin")
    print("state norm", float(state.norm()), "core norm", float(core.norm()))
