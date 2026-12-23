# E0 初步对照结果 + P0-D 根因重大修正（2026-12-23）

## 统一测试口径

`src/prefill_bench.c`：纯文本、无视觉/音频干扰、RKLLM 1.3.1、W8A8、3 核 NPU、4096 ctx。
每次输入使用唯一 token 序列（避免 RKLLM 1.3.1 的 KV-cache prefix reuse 命中跳过 prefill），
预热 1 次 + `clock_gettime` 测 3 次取平均，长度 64/128/256/512。

## E0 首批对照（纯文本 prefill tok/s）

| 模型 | Attention 架构 | 参数量 | 64 | 128 | 256 | 512 |
|---|---|---:|---:|---:|---:|---:|
| **Qwen2.5-1.5B** | 标准 Attention | 1.5 B | 226.6 | 225.0 | 223.7 | ❌ 死锁中断 |
| **EdgeIn Thinker** | 18 层 GatedDeltaNet + 6 层 full | ~2 B | 89.4 | 89.3 | 89.9 | 89.8 |

**初步结论**：标准 Attention 的 Qwen2.5-1.5B 达 **225 tok/s**，是 EdgeIn Thinker 89.5 tok/s 的 **2.5 倍**；
即使按参数量缩放（1.5/2 = 0.75）仍有约 1.9 倍差距。这印证了用户此前的判断：
**混合线性注意力在当前 RKLLM 1.3.1 上存在明显性能损失**，尚不能把 5% 完全归因于架构，但架构/ kernel 匹配度确实是主要嫌疑。

待补：Qwen3-1.7B（标准 Attention 近参数量对照）、Qwen3.5-0.8B / Qwen3.5-2B（混合线性注意力对照）。

## 重要方法学发现：KV cache reuse 会污染测量

- Qwen2.5（标准 Attention）：相同输入重复测量时 KV cache 复用成功，wall 时间恒定 ~85 ms（与长度无关，伪吞吐 4700 tok/s）。
- Thinker（混合线性注意力）：RKLLM 1.3.1 日志 `KV cache reuse failed: require full prefix match and cache_tokens < input_tokens ... Cache cleared`，每次等长输入都失败并清 cache，因此每次全量重算。
- 修正：每次 run 用唯一 token 序列（`ids[i] = 100 + ((i + g_seq*7919) % 8000)`），强制完整 prefill。

## P0-D 死锁根因重大修正（推翻此前「多 RKNN 上下文抢 NPU」假设）

在**纯 RKLLM 单模型、无视觉 RKNN、无音频 RKNN、无多模态、无 CLEAR/LOAD** 的 `prefill_bench` 中，
Qwen2.5-1.5B 跑到 N=512 时同样触发：

```
E RKNN: failed to submit!, op id: 0, run task counter: 0
E rkllm: matmul(w8a8) run failed
```

这证明：
1. **死锁不需要视觉/音频 RKNN 上下文参与**，也不需要 KV 重建或多模态注入；
2. 此前 v1/v2/v3 针对 `rkllm_clear_kv_cache` 与 `rknn_run` 排空延迟的三轮修复全部无效，逻辑上完全自洽；
3. 根因应重新定位为 **RKLLM 1.3.1 + RKNPU driver 0.9.8 在连续大量 prefill / 长上下文下的运行时稳定性 bug**（可能与 1.3.1 新增的线性注意力缓存复用策略及反复清 cache 有关，但标准 Qwen2.5 同样触发，说明不是线性注意力独有）。

后续 P0-D 排查建议：不再动服务端多模态路径，直接向 Rockchip 提交最小复现（单个 Qwen2.5-1.5B rkllm + prefill_bench 连续跑 64/128/256/512），并评估升级 rkllm-runtime / RKNPU driver。

## E1 硬件基线回顾

单 GEMM W8A8 峰值 0.964 TOPS（M=256，2048×6144）；Thinker 纯文本 89.5 tok/s ≈ 0.358 TOPS，
Qwen2.5-1.5B 225 tok/s ≈ 0.675 TOPS（按 3 GFLOP/token）≈ 单 GEMM 峰值的 70%。
因此 **标准 Attention 下 RKLLM 已能用到约 70% 的单 GEMM 吞吐**，而 Thinker 只有 37%——差距明确指向混合线性注意力。
