"""Verify single-step GDN delta-rule recurrence against transformers chunk_gated_delta_rule."""
import sys, json, torch
import torch.nn.functional as F
from types import SimpleNamespace
sys.path.insert(0, "/home/ycg/edgein")
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

cfg = json.load(open("/home/ycg/edgein/bf16/config.json"))["thinker_config"]["text_config"]
gdn_cfg = SimpleNamespace(**{
    "hidden_size": cfg["hidden_size"],
    "linear_num_value_heads": cfg["linear_num_value_heads"],
    "linear_num_key_heads": cfg["linear_num_key_heads"],
    "linear_key_head_dim": cfg["linear_key_head_dim"],
    "linear_value_head_dim": cfg["linear_value_head_dim"],
    "linear_conv_kernel_dim": cfg["linear_conv_kernel_dim"],
    "hidden_act": "silu", "rms_norm_eps": cfg["rms_norm_eps"], "dtype": None,
})
M = 64
D = gdn_cfg.linear_value_head_dim
H = gdn_cfg.linear_num_value_heads
torch.manual_seed(0)
gdn = Qwen3_5GatedDeltaNet(gdn_cfg, 0).eval()

x = torch.randn(1, M, cfg["hidden_size"]) * 0.3
with torch.no_grad():
    qkv_raw = gdn.in_proj_qkv(x).transpose(1, 2)
    b = gdn.in_proj_b(x)
    a = gdn.in_proj_a(x)
    mq = F.silu(gdn.conv1d(qkv_raw)[:, :, :M]).transpose(1, 2)
    q, k, v = torch.split(mq, [H * D, H * D, H * D], dim=-1)
    q = q.reshape(1, M, H, D); k = k.reshape(1, M, H, D); v = v.reshape(1, M, H, D)
    gg = -gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias)
    core_chunk, _ = gdn.chunk_gated_delta_rule(q, k, v, beta=b.sigmoid(), g=gg,
                                               use_qk_l2norm_in_kernel=True)
    S = torch.zeros(H, D, D)
    core_step = torch.zeros(1, M, H, D)
    qscale = 1.0 / (D ** 0.5)
    for t in range(M):
        qt = q[0, t]; kt = k[0, t]; vt = v[0, t]
        qt = qt * (qscale / (qt.norm(dim=-1, keepdim=True) + 1e-6))
        kt = kt * (1.0 / (kt.norm(dim=-1, keepdim=True) + 1e-6))
        beta = torch.sigmoid(b[0, t])
        ed = torch.exp(gg[0, t])
        for h in range(H):
            Sh = S[h]; kk = kt[h]; vv = vt[h]; qq = qt[h]; edh = ed[h]
            vpred = edh * (kk @ Sh)
            vnew = beta[h] * (vv - vpred)
            Sh = edh * Sh + torch.outer(kk, vnew)
            S[h] = Sh
            core_step[0, t, h] = qq @ Sh

a = core_chunk.reshape(-1).numpy(); bb = core_step.reshape(-1).numpy()
cos = float(a @ bb / (torch.tensor(a).norm().item() * torch.tensor(bb).norm().item()))
print("core_chunk norm", torch.tensor(a).norm().item(), "core_step norm", torch.tensor(bb).norm().item())
print("OVERALL cosine =", cos)
for t in [0, 1, 7, 31, 63]:
    aa = core_chunk[0, t].reshape(-1); cc = core_step[0, t].reshape(-1)
    c = float(aa @ cc / (aa.norm().item() * cc.norm().item()))
    print(f"  t={t:2d} cos={c:.6f} norm_chunk={aa.norm().item():.5f} norm_step={cc.norm().item():.5f}")
