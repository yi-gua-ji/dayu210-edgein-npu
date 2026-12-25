"""E6 diag: compare board M=1 layer-0 intermediates against PyTorch FP32."""
import sys, json, torch, numpy as np
import torch.nn.functional as F
from types import SimpleNamespace
from safetensors import safe_open
sys.path.insert(0, "/home/ycg/edgein")
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet, Qwen3_5MLP, Qwen3_5RMSNorm)

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
PREFIX = "thinker.model.language_model."
c = json.load(open("/home/ycg/edgein/bf16/config.json"))["thinker_config"]["text_config"]
gdn_cfg = SimpleNamespace(**{
    "hidden_size": c["hidden_size"], "linear_num_value_heads": c["linear_num_value_heads"],
    "linear_num_key_heads": c["linear_num_key_heads"], "linear_key_head_dim": c["linear_key_head_dim"],
    "linear_value_head_dim": c["linear_value_head_dim"], "linear_conv_kernel_dim": c["linear_conv_kernel_dim"],
    "hidden_act": "silu", "rms_norm_eps": c["rms_norm_eps"], "dtype": None,
})
M=1; D=gdn_cfg.linear_value_head_dim; H=gdn_cfg.linear_num_value_heads
ln1 = Qwen3_5RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"]).eval()
with safe_open(BF16, framework="pt", device="cpu") as f:
    p = PREFIX + "layers.0."
    ln1.weight.data.copy_(f.get_tensor(p+"input_layernorm.weight").float())
    gdn = Qwen3_5GatedDeltaNet(gdn_cfg, 0).eval()
    gdn.load_state_dict({k[len(p+"linear_attn."):]: f.get_tensor(k).float()
                         for k in f.keys() if k.startswith(p+"linear_attn.")}, strict=True)
    x = f.get_tensor(PREFIX+"embed_tokens.weight")[100:101].float().unsqueeze(0)
    with torch.no_grad():
        h0 = ln1(x)
        a = gdn.in_proj_a(h0).reshape(-1)
        b = gdn.in_proj_b(h0).reshape(-1)
        qkv_raw = gdn.in_proj_qkv(h0).transpose(1, 2)
        z = gdn.in_proj_z(h0).reshape(1, M, -1, D)
        mq = F.silu(gdn.conv1d(qkv_raw)[:, :, :M]).transpose(1, 2)
        q, k, v = torch.split(mq, [H*D, H*D, H*D], dim=-1)
        q = q.reshape(1,M,H,D); k = k.reshape(1,M,H,D); v = v.reshape(1,M,H,D)
        qq = q * ((D**-0.5)/(q.norm(dim=-1,keepdim=True)+1e-6))
        kk = k * (1.0/(k.norm(dim=-1,keepdim=True)+1e-6))
        beta = b.sigmoid()
        ed = (-gdn.A_log.float().exp()*F.softplus(a.float()+gdn.dt_bias)).exp()
        S = torch.zeros(H,D,D)
        core = torch.zeros(1,M,H,D)
        qk_ref = float((qq[0,0,0]*kk[0,0,0]).sum())
        vnorm_ref = float(v[0,0,0].norm())
        print(f"DIAG h0 sq={float((q[0,0,0]**2).sum()):.5f} sk={float((k[0,0,0]**2).sum()):.5f} "
              f"rq={D**-0.5/(float(q[0,0,0].norm())+1e-6):.5f} rk={1/(float(k[0,0,0].norm())+1e-6):.5f} "
              f"qk={qk_ref:.5f} vnorm={vnorm_ref:.5f}")
        for hh in range(H):
            Sh=S[hh]; kt=kk[0,0,hh]; vt=v[0,0,hh]; q0=qq[0,0,hh]
            vpred=ed[hh]*(kt@Sh); vnew=beta[hh]*(vt-vpred)
            Sh=ed[hh]*Sh+torch.outer(kt,vnew); S[hh]=Sh
            core[0,0,hh]=q0@Sh
            if hh == 0:
                print(f"DIAG h0 core_raw_norm={float(core[0,0,0].norm()):.6f} "
                      f"beta={float(beta[0]):.5f} ed={float(ed[0]):.5f} qk={qk_ref:.5f} vnorm={vnorm_ref:.5f}")
        normed = gdn.norm(core.reshape(-1,D), z.reshape(-1,D)).reshape(1,M,-1)
        of = gdn.out_proj(normed)
        var0 = float((core[0,0,0]**2).sum())
        zn = gdn.norm(core.reshape(-1,D), z.reshape(-1,D)).reshape(1,M,-1)
        print(f"DIAG h0 normed_norm={float(zn.norm()):.6f} core0={zn[0,0,0].item():.6f},{zn[0,0,1].item():.6f},{zn[0,0,2].item():.6f} "
              f"zmax={float(z.max()):.4f} zmin={float(z.min()):.4f}")
        print(f"DIAG h0 r={1/(var0/D+1e-6)**0.5:.5f} "
              f"nw={gdn.norm.weight[0].item():.5f},{gdn.norm.weight[1].item():.5f},{gdn.norm.weight[2].item():.5f} "
              f"z={z[0,0,0,0].item():.5f},{z[0,0,0,1].item():.5f},{z[0,0,0,2].item():.5f} "
              f"normed_norm={float(normed.norm()):.5f}")

refs = {
    "x0": x.reshape(-1).numpy(), "h0": h0.reshape(-1).numpy(),
    "a16": a.numpy(), "b16": b.numpy(), "qkv": qkv_raw.reshape(-1).numpy(),
    "z": z.reshape(-1).numpy(), "mqkv": mq.reshape(-1).numpy(),
    "core_h0": core.reshape(-1).numpy()[:D], "ao": normed.reshape(-1).numpy(),
    "of": of.reshape(-1).numpy(),
}
for tag, ref in refs.items():
    got = np.fromfile(f"/home/ycg/edgein/e6d/e6d_{tag}.bin", dtype=np.float32)
    rn = np.linalg.norm(ref); gn = np.linalg.norm(got)
    cos = float(ref @ got / (rn * gn)) if rn * gn > 0 else 0
    print(f"{tag:<10s} cos={cos:+.6f}  ref_norm={rn:8.4f}  board_norm={gn:8.4f}  ref0={ref[0]:+.5f} got0={got[0]:+.5f}")
