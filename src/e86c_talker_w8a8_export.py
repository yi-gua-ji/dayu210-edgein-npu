"""E8.6c: W8A8 quantize Talker backbone/residual projections with real activation calibration.

Sensitive logits/embedding heads stay FP16 (T_text_embedding_proj, T_q0_head,
T_codec_eos_head, F_res_heads). All other 56 projections are quantized to W8A8
using activations captured from the real PyTorch Talker forward pass.
Run on chunge: python3 src/e86c_talker_w8a8_export.py
"""
import os, sys, json, time
import numpy as np
import torch
from safetensors.torch import load_file
from rknn.api import RKNN

ROOT = "/home/ycg/edgein"
ALGO = os.environ.get("E86C_ALGO", "normal")
OUT = ROOT + "/e84_talker_w8a8_" + ALGO
CAL = ROOT + "/e86c_calib_" + ALGO
os.makedirs(OUT, exist_ok=True)
os.makedirs(CAL, exist_ok=True)
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + "/bf16")
from talker_edgeinstant import Talker, GROUPS

cfg = json.load(open(ROOT + "/bf16/config.json"))
tc = cfg["talker_config"]
stored = load_file(ROOT + "/bf16/model-duplex.safetensors")
tw_all = {k[len("talker."):]: v for k, v in stored.items() if k.startswith("talker.")}
sc = {k[:-len(".int8_scale")]: v.float() for k, v in tw_all.items() if k.endswith(".int8_scale")}
tw = {}
for k, v in tw_all.items():
    if k.endswith(".int8_scale"):
        continue
    tw[k] = (v.float() * sc[k].reshape(-1, *([1] * (v.ndim - 1)))).to(torch.bfloat16) if k in sc else v

def w32(k):
    v = tw_all[k].float()
    if k in sc:
        v = v * sc[k].reshape(-1, *([1] * (v.ndim - 1)))
    return v.contiguous()

talker = Talker(tc).eval()
talker.load_state_dict(tw, strict=True)
talker.cuda().to(torch.bfloat16)

# ---- capture real activations from an 8-frame generation ----
acts = {}
hooks = []
def make_hook(name):
    def fn(m, inp, out):
        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu().numpy()
        if name not in acts:
            acts[name] = []
        acts[name].append(x)
    return fn
for name, mod in talker.named_modules():
    if isinstance(mod, torch.nn.Linear):
        hooks.append(mod.register_forward_hook(make_hook(name)))

feat = np.fromfile(ROOT + "/e6_feat.bin", np.float32).reshape(-1, 6, 2048)[0]
text_feat = torch.tensor(np.concatenate([feat[0], feat[4], feat[5]]), device="cuda", dtype=torch.bfloat16)[None]
with torch.inference_mode():
    cache = None
    prev_codes = None
    for i in range(8):
        text = talker.text_embedding.proj(text_feat).unsqueeze(1)
        if cache is None:
            inputs = torch.cat((talker.prefix, talker.codec_bos.view(1, 1, -1) + text), dim=1)
        else:
            inputs = talker.history_features(prev_codes)[:, None] + text
        out = talker.backbone(inputs_embeds=inputs, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        hidden = out.last_hidden_state[:, -1]
        logits = torch.cat((talker.q0_head(hidden), talker.codec_eos_head(hidden)), dim=-1).float()
        q0 = logits[:, :talker.codebook_size].argmax(dim=-1)
        codes = talker.residual_predictor.generate(hidden, q0)
        prev_codes = codes
        print(f"E86C CALIB FRAME {i} q0={int(q0[0])}", flush=True)
for h in hooks:
    h.remove()
print(f"E86C CAPTURED {len(acts)} linear inputs", flush=True)

# ---- build target list: (rknn_name, [linear_weight_keys]) ----
targets = []
for pfx, nl, tag in [("backbone.layers", 12, "F_backbone"),
                     ("residual_predictor.backbone.layers", 2, "F_rp")]:
    for l in range(nl):
        p = f"{pfx}.{l}."
        qk = [p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"]
        gu = [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"]
        targets.append((f"{tag}_L{l:02d}_qkv", qk))
        targets.append((f"{tag}_L{l:02d}_gate_up", gu))
        targets.append((f"T_{p[:-1].replace('.', '_')}_self_attn_o_proj", [p + "self_attn.o_proj.weight"]))
        targets.append((f"T_{p[:-1].replace('.', '_')}_mlp_down_proj", [p + "mlp.down_proj.weight"]))

def export_w8a8(name, keys):
    W = torch.cat([w32(k) for k in keys], dim=0)
    cal = []
    for k in keys:
        mn = k[:-len(".weight")]
        arr = np.concatenate(acts[mn], axis=0)
        cal.append(arr)
    n = min(len(a) for a in cal)
    X = np.concatenate([a[:n] for a in cal], axis=0).astype(np.float32)
    if X.shape[0] > 64:
        idx = np.linspace(0, X.shape[0] - 1, 64).astype(int)
        X = X[idx]
    cal_txt = f"{CAL}/{name}.txt"
    lines = []
    for j in range(X.shape[0]):
        p = f"{CAL}/{name}_{j:02d}.npy"
        np.save(p, X[j:j+1].reshape(1, -1))
        lines.append(p)
    open(cal_txt, "w").write("\n".join(lines) + "\n")
    onnx_p = f"{CAL}/{name}.onnx"
    rknn_p = f"{OUT}/{name}.rknn"
    in_f, out_f = W.shape[1], W.shape[0]
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(in_f, out_f, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(W)
        def forward(self, x):
            return self.lin(x)
    torch.onnx.export(M().eval(), (torch.zeros(1, in_f),), onnx_p, opset_version=17,
                      do_constant_folding=True, dynamo=False,
                      input_names=["x"], output_names=["y"])
    r = RKNN(verbose=False)
    r.config(target_platform="rk3588", quantized_dtype="w8a8", quantized_algorithm=ALGO)
    assert r.load_onnx(onnx_p) == 0, f"load {name}"
    ret = r.build(do_quantization=True, dataset=cal_txt)
    assert ret == 0, f"build {name} ret={ret}"
    r.export_rknn(rknn_p)
    r.release()
    os.remove(onnx_p)
    return os.path.getsize(rknn_p)

t0 = time.perf_counter()
total = 0
for i, (name, keys) in enumerate(targets):
    sz = export_w8a8(name, keys)
    total += sz
    if (i + 1) % 10 == 0 or i == len(targets) - 1:
        print(f"E86C {i+1}/{len(targets)} {name} {sz/1e6:.2f}MB elapsed={time.perf_counter()-t0:.1f}s", flush=True)
print(f"E86C DONE {len(targets)} w8a8 rknn total={total/1e6:.1f}MB time={time.perf_counter()-t0:.1f}s", flush=True)
