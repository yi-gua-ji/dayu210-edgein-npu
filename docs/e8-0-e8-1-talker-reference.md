# E8.0 / E8.1：Talker 与 Codec 架构审计及 PyTorch 原生语音参考

日期：2026-12-25
环境：chunge（RTX 4090，torch 2.14.1+cu130，transformers 5.12.1）
权重：`bf16/model-duplex.safetensors`（508 MB）

## 结论

1. **权重与代码完全齐备**：`model-duplex.safetensors` 共 734 个张量，其中 `talker.*` 364 个、`codec.*` 333 个、`state_head.*` 37 个；发布包自带 `talker_edgeinstant.py`、`codec_edgeinstant.py`、`codec_stream.py`，官方 `components.py:load_components` 可以 `strict=True` 加载全部权重。
2. **关键坑：W8A8 权重为 INT8 存储 + 逐输出通道 `int8_scale`**。Talker 有 148 个、Codec 有 62 个 `*.int8_scale`；直接把 INT8 权重当 BF16 使用会让 PCM 饱和到 ±1（实测 RMS 0.9997）。按 `w.float() * scale[:, None]` 反量化后恢复正常（peak 0.3965、RMS 0.0630）。
3. **chunge 上 PyTorch 原生语音生成已跑通**（`src/e81_talker_ref.py`）：用 E6 真实 Thinker 隐藏态（层 0/16/23 拼成 6144 维）驱动 Talker，生成 16 组 RVQ code 并流式解码为 24 kHz PCM。64 帧（5.12 s 音频）总耗时 `gen 1516.7 ms + dec 509.2 ms`，**RTF = 0.396**（含首帧 561.9 ms 预热；稳态约 0.29），首帧延迟 561.9 ms。

## E8.0 架构与权重清单

| 模块 | 张量数 | 关键结构 |
|---|---:|---|
| `talker.backbone` | 219 | Qwen3 12 层，hidden 1024、16 q heads / 8 kv heads、head_dim 128、GQA、RoPE θ=1e6 |
| `talker.residual_predictor` | 99 | Qwen3 2 层 + 14 组 code embeddings + 15 个 2048 分类头；5 组残差 codebook 自回归 |
| `talker.codec_history_embeddings` / heads | 46 | 16 组 codebook 历史嵌入、q0_head、codec_eos_head、read_head、text_embedding |
| `codec.pre_transformer` | 151 | 8 层 sliding-window 72 的 Transformer（latent 1024 → hidden 512） |
| `codec.decoder` | 118 | 因果卷积 + 转置卷积上采样（8×5×4×3×2×2 = 1920 samples/frame） |
| `codec.quantizer` | 36 | RVQ：首层 1 组 + 其余 15 组，codebook 2048、dim 256 |
| `codec.upsample` / `pre_conv` | 28 | ConvNeXt 上采样块与因果 pre_conv |

- 采样率 24 kHz，12.5 Hz 帧率（每帧 1920 samples = 80 ms 音频），16 个 quantizer；
- `feature_layers=[0,16,24]`（0-based 最后层 23）、`feature_width=6144` = 3 层 × 2048；
- Talker 采样：`top_k=50`、`temperature=0.9`、`repetition_penalty=1.05`、`max_frames=1536`。

## E8.1 参考实现（`src/e81_talker_ref.py`）

单帧生成流程与 `edgeinstant/runtime/speech.py:advance_talker` 一致：

```text
text_feat[1,6144] → text_embedding.proj → [1,1,1024]
首帧: concat(prefix[1,9,1024], codec_bos + text) → backbone
后续帧: history_features(prev_codes)[:,None] + text → backbone (KV cache)
hidden → q0_head + codec_eos_head → top-k 采样 q0
residual_predictor.generate(hidden, q0) → 16 个 codes
CodecStream._step(codes[1,1,16]) → 1920 samples PCM
```

实测（64 帧）：

| 指标 | 结果 |
|---|---:|
| 权重加载（含 210 个 INT8 scale 反量化） | 2538.9 ms |
| 首帧延迟（含 CUDA 预热） | 561.9 ms |
| 64 帧 Talker 生成 | 1516.7 ms（稳态 ~15.2 ms/帧） |
| 64 帧 Codec 流式解码 | 509.2 ms（~8.0 ms/帧） |
| 音频时长 | 5.120 s |
| RTF（含预热） | **0.396**（稳态 ~0.29） |
| PCM 峰值 / RMS | 0.3965 / 0.0630 |

## E8.2 待查项

初测流式 `CodecStream._step` 与整段 `codec(codes)` 的 `cos=0.987657`、`maxdiff=2.0`，已定位为**诊断脚本自身的反量化键错误**：`int8_scale` 字典键未先去掉 `codec.` 前缀，导致 62 个 INT8 权重全部跳过反量化，整段与流式均饱和到 ±1（RMS≈0.9996），该 cosine 只是未反量化状态下的巧合。

修正后（`src/e82_codec_verify.py`）在 64 帧 / 5.12 s 音频上复验通过：

| 指标 | 流式 `CodecStream._step` | 整段 `codec(codes)` | 对照 |
|---|---:|---:|---:|
| PCM peak / RMS | 0.3965 / 0.0630 | 0.3945 / 0.0630 | 一致 |
| 逐样本 cosine | — | — | **0.999791** |
| max / RMS 绝对误差 | — | — | 0.034180 / 0.001295 |

逐帧 cosine 从第 16 帧起稳定在 0.99969～0.99997，无累积漂移，符合发布包「一致到 bf16 舍入量级」的说明。**E8.2 Codec 流式精度验证通过**，下一步是 RVQ Codec 独立导出与板端移植。

## 下一步

1. E8.2：定位流式/整段 Codec 偏差，导出 RVQ Codec 独立子图并验证 PCM；
2. E8.3/E8.4：板端 Talker 单步推理，接入 E6 Thinker 隐藏态；
3. E7.6 收尾：将 E7.7 已验证的官方 8 层声学链路内联进 `e76_duplex_server.c`，替换当前旧语义输入。
