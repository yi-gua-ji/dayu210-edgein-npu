"""E4: recalibrate W8A8 GEMM subgraphs with real layer-0 intermediate activations."""
import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from rknn.api import RKNN
sys.path.insert(0, "/home/ycg/edgein")
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5RMSNorm
from types import SimpleNamespace

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
OUT = "/home/ycg/edgein/e4-runtime"
M = 64
P = "thinker.model.language_model.layers.0."
cfg = json.load(open("/home/ycg/edgein/bf16/config.json"))
tcfg = cfg["thinker_config"]["text_config"]

with safe_open(BF16, framework="pt", device="cpu") as f:
    embed = f.get_tensor("thinker.model.language_model.embed_tokens.weight").float()
    sd = {k[len(P + "linear_attn."):]: f.get_tensor(k).float()
          for k in f.keys() if k.startswith(P + "linear_attn.")}
    w_in_ln = f.get_tensor(P + "input_layernorm.weight").float()
    w_post_ln = f.get_tensor(P + "post_attention_layernorm.weight").float()
    mlp_w = {k: f.get_tensor(k).float() for k in f.keys() if k.startswith(P + "mlp.") and k.endswith(".weight")}

gdn_cfg = SimpleNamespace(**{
    "hidden_size": tcfg["hidden_size"],
    "linear_num_value_heads": tcfg["linear_num_value_heads"],
    "linear_num_key_heads": tcfg["linear_num_key_heads"],
    "linear_key_head_dim": tcfg["linear_key_head_dim"],
    "linear_value_head_dim": tcfg["linear_value_head_dim"],
    "linear_conv_kernel_dim": tcfg["linear_conv_kernel_dim"],
    "hidden_act": "silu", "rms_norm_eps": tcfg["rms_norm_eps"], "dtype": None,
})
gdn = Qwen3_5GatedDeltaNet(gdn_cfg, 0).eval()
gdn.load_state_dict(sd, strict=True)
ln1 = Qwen3_5RMSNorm(tcfg["hidden_size"], eps=tcfg["rms_norm_eps"]).eval(); ln1.weight.data.copy_(w_in_ln)
ln2 = Qwen3_5RMSNorm(tcfg["hidden_size"], eps=tcfg["rms_norm_eps"]).eval(); ln2.weight.data.copy_(w_post_ln)

cal = {"e2_attn_in": [], "e2_attn_out": [], "e2_mlp_up": [], "e2_mlp_down": []}
with torch.no_grad():
    for s in range(8):
        x = embed[100 + s * M:100 + (s + 1) * M].unsqueeze(0)
        h = ln1(x)
        mixed = gdn.in_proj_qkv(h).transpose(1, 2)
        z = gdn.in_proj_z(h).reshape(1, M, -1, 128)
        b = gdn.in_proj_b(h); a = gdn.in_proj_a(h)
        mq = F.silu(gdn.conv1d(mixed)[:, :, :M]).transpose(1, 2)
        q, k, v = torch.split(mq, [2048, 2048, 2048], dim=-1)
        q = q.reshape(1, M, 16, 128); k = k.reshape(1, M, 16, 128); v = v.reshape(1, M, 16, 128)
        core_pre, _ = gdn.chunk_gated_delta_rule(q, k, v, beta=b.sigmoid(),
                        g=-gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias),
                        use_qk_l2norm_in_kernel=True)
        normed = gdn.norm(core_pre.reshape(-1, 128), z.reshape(-1, 128)).reshape(1, M, -1)
        x1 = x + gdn.out_proj(normed)
        h2 = ln2(x1)
        gate = F.linear(h2, mlp_w[P + "mlp.gate_proj.weight"])
        up = F.linear(h2, mlp_w[P + "mlp.up_proj.weight"])
        act = F.silu(gate) * up
        cal["e2_attn_in"].append(h.reshape(M, 2048).numpy())
        cal["e2_attn_out"].append(normed.reshape(M, 2048).numpy())
        cal["e2_mlp_up"].append(h2.reshape(M, 2048).numpy())
        cal["e2_mlp_down"].append(act.reshape(M, 6144).numpy())

def export(name, weights, in_dim):
    import onnx
    X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [M, in_dim])
    outs = [onnx.helper.make_tensor_value_info(f"Y{i}", onnx.TensorProto.FLOAT, [M, w.shape[0]])
            for i, w in enumerate(weights)]
    nodes, inits = [], []
    for i, w in enumerate(weights):
        nodes.append(onnx.helper.make_node("MatMul", ["X", f"W{i}"], [f"Y{i}"]))
        inits.append(onnx.numpy_helper.from_array(np.ascontiguousarray(w.detach().numpy().T), name=f"W{i}"))
    g = onnx.helper.make_graph(nodes, name, [X], outs, inits)
    m = onnx.helper.make_model(g, opset_imports=[onnx.helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    p = f"{OUT}/{name}.onnx"; onnx.save(m, p)
    d = f"{OUT}/cal2_{name}"; os.makedirs(d, exist_ok=True)
    lines = []
    for i, arr in enumerate(cal[name]):
        fp = f"{d}/c{i}.npy"; np.save(fp, arr.astype(np.float32)); lines.append(fp)
    txt = f"{d}/dataset.txt"; open(txt, "w").write("\n".join(lines) + "\n")
    rknn = RKNN(verbose=False)
    rknn.config(target_platform="rk3588", quantized_dtype="w8a8", quantized_algorithm="normal")
    assert rknn.load_onnx(p) == 0
    assert rknn.build(do_quantization=True, dataset=txt) == 0
    out = f"{OUT}/{name}_w8a8.rknn"
    rknn.export_rknn(out); rknn.release()
    print("RECAL", name, f"{os.path.getsize(out)/1e6:.1f}MB", flush=True)

export("e2_attn_in", [gdn.in_proj_a.weight, gdn.in_proj_b.weight, gdn.in_proj_qkv.weight, gdn.in_proj_z.weight], 2048)
export("e2_attn_out", [gdn.out_proj.weight], 2048)
export("e2_mlp_up", [mlp_w[P + "mlp.gate_proj.weight"], mlp_w[P + "mlp.up_proj.weight"]], 2048)
export("e2_mlp_down", [mlp_w[P + "mlp.down_proj.weight"]], 6144)
print("E4-RECAL-DONE", flush=True)
