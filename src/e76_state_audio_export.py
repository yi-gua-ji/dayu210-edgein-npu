"""E7.6-A: export StateHead-compatible 48-token audio encoder (8 chunks x 50 frames) to ONNX/RKNN."""
import os, sys, json, numpy as np, torch
from safetensors.torch import load_file
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder, Qwen3OmniMoeAudioEncoderConfig)
sys.path.insert(0, "/home/ycg/edgein")
from edgeinstant.hf.audio_model import AudioProjector

BF16 = "/home/ycg/edgein/bf16"
OUT = "/home/ycg/edgein/out"
TORCH_SDPA = torch.nn.functional.scaled_dot_product_attention

def _sdpa_no_gqa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    if enable_gqa and query.shape[-3] != key.shape[-3]:
        rep = query.shape[-3] // key.shape[-3]
        key = key.repeat_interleave(rep, dim=-3)
        value = value.repeat_interleave(rep, dim=-3)
    return TORCH_SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                      is_causal=is_causal, scale=scale, enable_gqa=False)

cfg = json.load(open(f"{BF16}/config.json"))
ac = cfg["audio_config"]
drop = {"_name_or_path", "architectures", "id2label", "label2id", "problem_type",
        "chunk_size_feedforward", "is_encoder_decoder", "output_attentions",
        "output_hidden_states", "return_dict", "tf_legacy_loss", "task_specific_params",
        "pruned_heads", "use_bfloat16", "add_cross_attention", "cross_attention_hidden_size",
        "decoder_start_token_id", "eos_token_id", "bos_token_id", "pad_token_id", "sep_token_id",
        "prefix", "finetuning_task", "tokenizer_class", "torchscript", "dtype"}
acfg = Qwen3OmniMoeAudioEncoderConfig(**{k: v for k, v in ac.items() if k not in drop})
acfg._attn_implementation = "eager"
tower = Qwen3OmniMoeAudioEncoder(acfg).eval()
proj = AudioProjector(cfg["projector_config"]).eval()
wa = load_file(f"{BF16}/model-v2m-audio.safetensors")
tower.load_state_dict({k[len("audio_tower."):]: v for k, v in wa.items() if k.startswith("audio_tower.")}, strict=True)
proj.load_state_dict({k[len("align."):]: v for k, v in wa.items() if k.startswith("align.")}, strict=True)
print("E76 WEIGHTS LOADED", flush=True)

MEL_FRAMES = 400
SLOTS = 48
CHUNKS = 8
CHUNK_FRAMES = 50

class StateAudioWrap(torch.nn.Module):
    def __init__(self, tw, pj):
        super().__init__()
        self.tw = tw; self.pj = pj
        self.register_buffer("lens", torch.tensor([MEL_FRAMES], dtype=torch.long))
        self.register_buffer("chunk_lengths", torch.full((CHUNKS,), CHUNK_FRAMES, dtype=torch.long))
        self.register_buffer("valid", torch.arange(SLOTS, dtype=torch.long))
        self.register_buffer("cu_seqlens", torch.tensor([0, SLOTS], dtype=torch.int32))
        tw.conv_chunksize = 1

    def forward(self, input_features):  # (1,128,400)
        mel = input_features
        chunks = mel.reshape(1, 128, CHUNKS, CHUNK_FRAMES).transpose(1, 2).reshape(CHUNKS, 128, CHUNK_FRAMES).contiguous()
        hidden = self.tw(
            input_features=mel, feature_lens=self.lens, padded_feature=chunks,
            chunk_lengths=self.chunk_lengths, valid_indices=self.valid,
            cu_seqlens=self.cu_seqlens).last_hidden_state
        return self.pj(hidden)

wrap = StateAudioWrap(tower, proj).eval()
mel = torch.from_numpy(np.fromfile("/home/ycg/edgein/out/mel_voice0.bin", np.float32)
                       .reshape(1, 128, 403)[:, :, :MEL_FRAMES].copy())
with torch.no_grad():
    ref = wrap(mel)
print("E76 TORCH OUT", tuple(ref.shape), "norm", float(ref.norm()), flush=True)

torch.nn.functional.scaled_dot_product_attention = _sdpa_no_gqa
onnx_path = f"{OUT}/edgein_state_audio.onnx"
torch.onnx.export(wrap, (mel,), onnx_path, opset_version=18, dynamo=False, do_constant_folding=True,
                  input_names=["input_features"], output_names=["audio_embed"])
import onnxruntime as ort
s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
o = torch.from_numpy(s.run(["audio_embed"], {"input_features": mel.numpy()})[0])
cos = float((o.reshape(-1) @ ref.reshape(-1)) / (o.norm() * ref.norm()))
print(f"E76 ONNX vs TORCH shape={tuple(o.shape)} cos={cos:.6f}", flush=True)
np.array(mel.numpy(), np.float32).tofile(f"{OUT}/e76_mel400.bin")

if os.environ.get("E76_RKNN"):
    from rknn.api import RKNN
    r = RKNN(verbose=False)
    r.config(target_platform="rk3588")
    r.load_onnx(onnx_path)
    r.build(do_quantization=False)
    rk = f"{OUT}/edgein_state_audio_rk3588.rknn"
    r.export_rknn(rk)
    r.init_runtime()
    sim = np.asarray(r.inference(inputs=[mel.numpy()])[0]).reshape(o.shape).astype(np.float32)
    c2 = float((sim.ravel() @ o.numpy().ravel()) / (np.linalg.norm(sim) * np.linalg.norm(o.numpy())))
    print(f"E76 RKNN sim vs ONNX shape={sim.shape} cos={c2:.6f}", flush=True)
    r.release()
print("E76-DONE", flush=True)
