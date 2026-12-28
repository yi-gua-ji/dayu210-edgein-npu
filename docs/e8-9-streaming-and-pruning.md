# E8.9：流式逐帧解码与轻量 Vocoder 可行性核验

日期：2026-12-28
环境：chunge（导出/消融）、DAYU210（RKNPU 0.9.8 / `CORE_0`）

## 结论

- **流式逐帧解码精确可行**：Codec 全因果，独立解码 N 帧与 8 帧整段解码的前 N 帧逐位一致（cos `1.000000`、rms_diff `0.000000`）。配合 RKNN 预热，首帧音频延迟从 915.8 ms 降到 **396.9 ms**；但 1 帧块重复支付核初始化开销，总耗时升到 1519.1 ms（RTF 2.373），适合「低首帧延迟」模式，交互默认仍建议 8 帧整块（RTF 1.556）。
- **轻量 Vocoder 无法靠裁剪现有权重实现**：裁 ConvTranspose k16→8 使波形 cos 跌到 0.0066，裁 causal conv k7→3 跌到 0.73～0.77；唯一保真的 ConvNeXt dwconv k7→3（cos 0.9899）只省 2.2 MB（<1%）。要硬达 RTF < 1 需重训轻量声码器匹配 16 路 RVQ codes。

## 1. 流式精确性（PyTorch，8 帧 codes 前 N 帧）

| 独立解码帧数 | 与 8 帧整段前 N 帧 cosine | rms_diff |
|---:|---:|---:|
| 1 | 1.000000 | 0.000000 |
| 2 | 1.000000 | 0.000000 |
| 4 | 1.000000 | 0.000000 |
| 8 | 1.000000 | 0.000000 |

原因：`Qwen3OmniMoeCausalConvNet` / `_CausalTransConvNet` / sliding-window causal attention 均为因果且无跨帧状态缓存，每个块从零左 padding 开始，因此前 N 帧输出与整段完全一致，**无需历史帧缓存，也无块边界伪影**。

## 2. 板端 1/4/8 帧 Codec 耗时

`src/e89_codec_stream_export.py` 导出固定帧数 FP16 RKNN（`E89_FRAMES=1|4`），`e83_codec_probe` 实测中位：

| 帧数 | 音频时长 | RKNN 大小 | 板端耗时 | RTF |
|---:|---:|---:|---:|---:|
| 1 | 0.08 s | 231.1 MB | 99.87 ms | 1.248 |
| 4 | 0.32 s | 234.2 MB | 325.43 ms | 1.017 |
| 8 | 0.64 s | 235.3 MB | 621.43 ms | 0.971 |

每帧边际成本约 78 ms，另有约 22 ms 固定开销，因此小块吞吐劣于整块。

## 3. 端到端流式集成与预热收益

`src/e89_codec_stream.h` 提供 1 帧 Codec 解码器（16 int32 codes → 1920 fp32 PCM），接入 `src/e84_talker_fused.c`：每帧 Talker 产出 codes 后立即解码并写出 PCM。`E84_WARMUP=1` 在计时前预加载全部 56 个 Talker RKNN 上下文。Talker 采用 mix3（后续帧边际 453.5 ms / 8 帧，单轮含首帧约 688 ms）：

| 配置 | 首帧音频延迟 | 8 帧总耗时 | 总 RTF |
|---|---:|---:|---:|
| 未预热 + 1 帧流式 | 915.8 ms | 2051.4 ms | 3.205 |
| **预热 + 1 帧流式** | **396.9 ms** | 1519.1 ms | 2.373 |
| 预热 + 8 帧整块（Codec hybrid） | ~995.7 ms（连续边际；单轮约 1230 ms） | **995.7 ms** | **1.556**（单轮 1.922） |

首帧 915.8 ms 中约 530 ms 是 RKNN 上下文懒加载（E8.10 修正口径），预热后首帧延迟降 57%（396.9 ms = Talker 首帧 10 prefix token ~294.9 ms + Codec 1 帧 102.0 ms）。**预热比缩小分块更能降低首帧延迟**；常驻服务应在启动时预热 Talker/Codec 全部上下文。

## 4. 轻量 Vocoder 消融（`src/e89_codec_prune.py`）

原始卷积权重 234.6 MB；裁 kernel 时保留最右侧（最新）tap 并同步缩短 padding/right_pad，保持输出长度 15360 samples 不变：

| 配置 | cosine | conv 权重 | 判定 |
|---|---:|---:|---|
| 基线 | 1.000000 | 234.6 MB | — |
| Decoder CausalConv k7→3 | 0.729974 | 194.8 MB | 不可接受 |
| Residual CausalConv k7→3 | 0.768736 | 207.4 MB | 不可接受 |
| ConvTranspose k16→8 | 0.006583 | 192.4 MB | 完全破坏相位 |
| ConvNeXt dwconv k7→3 | 0.989897 | 232.4 MB | 仅省 2.2 MB |
| 全部 k3 + trans8 | -0.018515 | 129.6 MB | 不可用 |

大核卷积与转置卷积承载波形相位细节，权重裁剪不可行。真正轻量 Vocoder 需重训（例如蒸馏到小通道/浅层 HiFi-GAN 类结构）并保持与现有 16 路 RVQ codes 的对齐，属模型改动而非部署优化。

## 5. 推荐工作点

- **交互默认（P3）**：PC SAPI TTS；板端常驻服务启动时预热全部 RKNN 上下文。
- **原生语音低延迟模式**：预热 + 1 帧流式（首帧 396.9 ms），配合 PC 端播放缓冲吸收帧间抖动。
- **原生语音高质量模式**：预热 + 8 帧整块 + Codec FP16（RTF 1.680，cos 0.999945）。
- **RTF < 1**：需重训轻量 Vocoder 或等待 RKNPU 多核修复。
