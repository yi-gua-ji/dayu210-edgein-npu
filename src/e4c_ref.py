"""E4c: layer-3 (full_attention) reference + W8A8 subgraphs with real activation calibration."""
import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from types import SimpleNamespace
from rknn.api import RKNN
sys.path.insert(0, "/home/ycg/edgein")
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention, Qwen3_5MLP, Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding, apply_rotary_pos_emb, eager_attention_forward,
)

BF16 = "/home/ycg/edgein/bf16/model-lm-0.safetensors"
OUT = "/home/ycg/edgein/e4c-runtime"
os.makedirs(OUT, exist_ok=True)
M = 64
P = "thinker.model.language_model.layers.3."
cfg = json.load(open("/home/ycg/edgein/bf16/config.json"))
t = cfg["thinker_config"]["text_config"]

with safe_open(BF16, framework="pt", device="cpu") as f:
    embed = f.get_tensor("thinker.model.language_model.embed_tokens.weight").float()
    sd = {k[len(P + "self_attn."):]: f.get_tensor(k).float()
          for k in f.keys() if k.startswith(P + "self_attn.")}
    mlp_sd = {k[len(P + "mlp."):]: f.get_tensor(k).float()
              for k in f.keys() if k.startswith(P + "mlp.")}
    w_in_ln = f.get_tensor(P + "input_layernorm.weight").float()
    w_post_ln = f.get_tensor(P + "post_attention_layernorm.weight").float()

cfg_obj = SimpleNamespace(**{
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
attn = Qwen3_5Attention(cfg_obj, 3).eval()
attn.load_state_dict(sd, strict=True)
mlp = Qwen3_5MLP(cfg_obj, t["intermediate_size"]).eval()
mlp.load_state_dict(mlp_sd, strict=True)
ln1 = Qwen3_5RMSNorm(t["hidden_size"], eps=t["rms_norm_eps"]).eval(); ln1.weight.data.copy_(w_in_ln)
ln2 = Qwen3_5RMSNorm(t["hidden_size"], eps=t["rms_norm_eps"]).eval(); ln2.weight.data.copy_(w_post_ln)
rope = Qwen3_5TextRotaryEmbedding(cfg_obj).eval()

def dump(tag, t):
    np.array(t.detach().float().reshape(-1).numpy(), dtype=np.float32).tofile(f"{OUT}/{tag}.bin")

def run_layer(x):
    xx = x.unsqueeze(0)
    h = ln1(xx)
    q_raw = attn.q_proj(h).view(1, M, -1, t["head_dim"] * 2)
    q, gate = torch.chunk(q_raw, 2, dim=-1)
    q = q.transpose(1, 2)
    gate = gate.reshape(1, M, -1)
    k = attn.k_norm(attn.k_proj(h).view(1, M, -1, t["head_dim"]).transpose(1, 2))
    q = attn.q_norm(q)
    v = attn.v_proj(h).view(1, M, -1, t["head_dim"]).transpose(1, 2)
    pos = torch.arange(M).unsqueeze(0)
    cos, sin = rope(xx, pos)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    mask = torch.zeros(M, M)
    mask[torch.triu(torch.ones(M, M, dtype=torch.bool), diagonal=1)] = torch.finfo(torch.float32).min
    ao, _ = eager_attention_forward(attn, q, k, v, mask, attn.scaling)
    ao = ao.reshape(1, M, -1).contiguous()  # eager_attention_forward already transposed(1,2)
    ao_raw = ao
    ao = ao * torch.sigmoid(gate)
    aout = attn.o_proj(ao)
    x1 = xx + aout
    h2 = ln2(x1)
    mo = mlp(h2)
    out = x1 + mo
    return dict(x=xx, h=h, q_proj=attn.q_proj(h), gate=gate, q=q, k=k, v=v,
                ao=ao, ao_raw=ao_raw, gate_sig=torch.sigmoid(gate), aout=aout, x1=x1, h2=h2, mlp=mo, out=out,
                act=F.silu(mlp.gate_proj(h2)) * mlp.up_proj(h2))

with torch.no_grad():
    r0 = run_layer(embed[100:100 + M])
    for tag in ["h", "q_proj", "gate", "gate_sig", "q", "k", "v", "ao", "ao_raw", "aout", "x1", "h2", "act", "out"]:
        dump("ref_" + tag, r0[tag][0] if r0[tag].ndim == 3 else r0[tag])
    print("ref_out norm", float(torch.linalg.norm(r0["out"])), flush=True)

    cal = {"f3_qkv": [], "f3_o": [], "f3_mlp_up": [], "f3_mlp_down": []}
    for s in range(8):
        r = run_layer(embed[100 + s * M:100 + (s + 1) * M])
        cal["f3_qkv"].append(r["h"][0].numpy())
        cal["f3_o"].append(r["ao"][0].numpy())
        cal["f3_mlp_up"].append(r["h2"][0].numpy())
        cal["f3_mlp_down"].append(r["act"][0].numpy())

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
    d = f"{OUT}/cal_{name}"; os.makedirs(d, exist_ok=True)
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
    print("EXPORT", name, f"{os.path.getsize(out)/1e6:.1f}MB", flush=True)

export("f3_qkv", [attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], 2048)
export("f3_o", [attn.o_proj.weight], 2048)
export("f3_mlp_up", [mlp.gate_proj.weight, mlp.up_proj.weight], 2048)
export("f3_mlp_down", [mlp.down_proj.weight], 6144)
# dump weights for CPU operators
for tag, tsr in [("w_in_ln", w_in_ln), ("w_post_ln", w_post_ln), ("w_q_norm", attn.q_norm.weight),
                 ("w_k_norm", attn.k_norm.weight)]:
    dump(tag, tsr)
print("E4C-REF-DONE", flush=True)
