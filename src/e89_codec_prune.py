"""E8.9: kernel-pruning ablation for the RVQ Codec decoder (streaming/lightweight Vocoder).

Crops causal conv kernels to their most recent taps and trims ConvTranspose kernels
while keeping exact output length [1, 8*1920]. Run on chunge: python3 src/e89_codec_prune.py
"""
import sys, json, copy, time
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = "/home/ycg/edgein"
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/bf16")
from codec_edgeinstant import EdgeInstantCodecDecoder, _CausalTransConvNet
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeCausalConvNet

cfg = json.load(open(ROOT + "/bf16/config.json"))
stored = load_file(ROOT + "/bf16/model-duplex.safetensors")
cw_all = {k[len("codec."):]: v for k, v in stored.items() if k.startswith("codec.")}
sc = {k[:-len(".int8_scale")]: v.float() for k, v in cw_all.items() if k.endswith(".int8_scale")}
cw = {k: (v.float() * sc[k].reshape(-1, *([1] * (v.ndim - 1)))).to(torch.float32) if k in sc else v.float()
      for k, v in cw_all.items() if not k.endswith(".int8_scale")}
base = EdgeInstantCodecDecoder(cfg["codec_config"]).eval()
base.load_state_dict(cw, strict=True)
codes = torch.tensor(np.fromfile(ROOT + "/out/e81_codes.bin", np.int64).reshape(1, -1, 16)[:, :8])
with torch.no_grad():
    ref = base(codes)[0].numpy()
print("E89 REF", ref.shape, "peak", np.abs(ref).max(), "rms", np.sqrt((ref * ref).mean()), flush=True)

def crop_causal(m: Qwen3OmniMoeCausalConvNet, k_new):
    k = m.conv.weight.shape[-1]
    if k_new >= k: return 0
    with torch.no_grad():
        m.conv.weight = torch.nn.Parameter(m.conv.weight[..., -k_new:].contiguous())
    m.conv.kernel_size = (k_new,)
    m.kernel_size = (k_new - 1) * m.dilation + 1
    m.padding = m.kernel_size - m.stride
    return k - k_new

def crop_trans(m: _CausalTransConvNet, k_new):
    k = m.conv.weight.shape[-1]
    if k_new >= k: return 0
    with torch.no_grad():
        m.conv.weight = torch.nn.Parameter(m.conv.weight[..., -k_new:].contiguous())
    m.conv.kernel_size = (k_new,)
    m.right_pad = k_new - m.conv.stride[0]
    return k - k_new

def apply_cfg(m, c_dec, c_res, c_trans, c_dw):
    cut = 0
    for mod in m.modules():
        if isinstance(mod, _CausalTransConvNet):
            cut += crop_trans(mod, c_trans) if mod.conv.weight.shape[-1] > 2 else 0
        elif isinstance(mod, Qwen3OmniMoeCausalConvNet):
            k = mod.conv.weight.shape[-1]
            if k > 1 and mod.conv.groups == mod.conv.in_channels:
                cut += crop_causal(mod, c_dw)
            elif k == 7:
                cut += crop_causal(mod, c_dec if mod.dilation == 1 else c_res)
            elif k == 3:
                cut += crop_causal(mod, 2)
    return cut

def stats(m):
    tot = sum(p.numel() for p in m.parameters() if p.ndim >= 3)
    with torch.no_grad():
        got = m(codes)[0].numpy()
    d = np.abs(ref - got)
    cos = float(ref @ got / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-30))
    return tot, cos, d.max(), np.sqrt((d * d).mean()), got.shape

base_tot, _, _, _, _ = stats(base)
print("E89 BASE CONV_PARAMS_MB", round(base_tot * 4 / 1e6, 1), flush=True)

configs = [
    ("dec7->3",      3, 7, 16, 7),
    ("res7->3",      7, 3, 16, 7),
    ("trans16->8",   7, 7,  8, 7),
    ("dw7->3",       7, 7, 16, 3),
    ("all_k3_t8",    3, 3,  8, 3),
    ("all_k5_t8",    5, 5,  8, 5),
    ("all_k3_t10",   3, 3, 10, 3),
]
for name, cd, cr, ct, cw_ in configs:
    m = copy.deepcopy(base)
    cut = apply_cfg(m, cd, cr, ct, cw_)
    tot, cos, mx, rms, shp = stats(m)
    print(f"E89 {name:14s} cos={cos:.7f} maxdiff={mx:.5f} rms_diff={rms:.6f} "
          f"conv_MB={tot*4/1e6:.1f} (cut_taps={cut}) out={tuple(shp)}", flush=True)
