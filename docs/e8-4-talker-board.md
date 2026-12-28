# E8.4 / E8.5：Talker 板端移植与原生语音闭环

日期：2026-12-28
环境：chunge（导出/参考）、DAYU210（RKNPU 0.9.8 / `CORE_0`）

## 结论

Talker 已拆分为 **148 个 M=1 FP16 RKNN 投影子图（639.1 MB，NPU）+ CPU 有状态算子**（Qwen3 RMSNorm / q_norm / k_norm、RoPE、GQA SDPA、KV cache、残差组采样），板端用 E6 真实 6144 维特征（层 0/16/23 拼接）跑通多帧自回归，并把生成的 codes 送入 Codec 得到 PCM，**原生语音输出链路端到端打通**。

数值验收：主干 12 层逐层 cos 0.999995；残差预测器首步 cos 0.999955、greedy codes 前 10/16 一致（后 6 个为 FP16 累积误差下的 argmax 翻转，且官方残差头本身使用温度 0.3/0.2 采样）。

性能：**8 帧（0.64 s 音频）Talker 1862.2 ms + Codec 714.0 ms = 2576.2 ms，RTF 4.025**，尚不能实时播放，下一阶段重点是投影 W8A8 与残差头合并。

## 导出与实现

- `src/e84_talker_export.py`：从 `model-duplex.safetensors` 反量化 148 个 `int8_scale` 后，为每个 2D Linear 导出 M=1 FP16 RKNN 子图，并导出 82 个 CPU 侧权重（norms、16 个 codebook embedding、prefix、codec_bos）。
- `src/e84_talker_step_ref.py` / `src/e84_layer_dump.py` / `src/e84_attn_debug.py`：chunge 侧单步参考与逐层/逐算子 golden。
- `src/e84_talker.c`：逐 token 投影 + **每层独立 KV cache**（`Cache C[12]`、`RC[2]`），Qwen3 注意力（16 q / 8 kv、head_dim 128、RoPE θ=1e6、q_norm/k_norm），5 组残差 RVQ 预测；`E84_FRAMES` 控制帧数，每帧用 `history_features(prev_codes) + text` 续跑。

## 板端逐项数值验收（首帧，E6 层 0/16/23 特征）

| 张量 | cosine | 板端 norm / 参考 norm |
|---|---:|---:|
| `text_embedding.proj` 输出 | 0.999994 | 3.0309 / 3.0291 |
| L0 `input_layernorm` 输出 | 0.999990 | 9.7676 / 9.7651 |
| L0 `q_norm` / `k_norm` 输出 | 0.999991 / 0.999993 | 47.305 / 47.3052 |
| L0 RoPE 后 q / k | 0.999988 / 0.999989 | 47.305 / 47.3129 |
| L0 v 投影 | 0.999991 | 5.8018 / 5.8036 |
| L0 head0 / head2 softmax | 0.999997 / 0.999964 | — |
| L0 `att` / `o_proj` 输出 | 0.999973 / 0.999985 | 1.1876 / 1.1887 |
| L0 / L1 / L5 / L11 hidden | **0.999995～0.999996** | 14.8699 / 14.8418 … 100.3769 / 100.7134 |
| `rp_in`（送入残差预测器） | 0.999974 | 93.2036 / 92.9615 |
| `rp_L00` / `rp_L01` | 0.999972 / 0.999979 | 18.8108 / 18.8290 … 36.7697 / 36.8268 |
| `rp_last`（残差首步输出） | **0.999955** | 75.1600 / 75.1531 |
| `q0` / greedy codes | 1995 = 1995；10/16 一致 | — |

## 端到端闭环与性能（8 帧）

```text
E6 隐藏态 [0,16,23] → 6144 维 → Talker 8 帧自回归 (1862.2 ms)
  → 8×16 int32 codes → Codec FP16 RKNN (714.0 ms)
  → 15360 samples / 0.64 s @ 24 kHz (peak 0.31567, rms 0.05076)
```

- 总耗时 2576.2 ms / 0.64 s 音频 = **RTF 4.025**（Talker 2.910 + Codec 1.116）；
- PCM 非静音且幅度正常，WAV 保存于 `chunge:~/edgein/out/e84_pcm.wav`。

## 关键坑

1. **12 层共享 Cache**：初版 `Cache C` 被 12 层共用，`len` 与 KV 缓冲互相覆盖，导致 L0 attention 从 head 2 起偏差、softmax 出现 109 个权重。改为 `Cache C[NL]` 与 `RC[2]` 每层独立后全部对齐。
2. **显式 final norm**：`Qwen3Model.forward` 末尾有 `self.norm`，但 C 的 `forward_tokens` 是手动逐层循环，**必须**在末尾显式调用 `rmsnorm(h, w_backbone_norm_weight)` 及残差预测器的 `rmsnorm(last, w_residual_predictor_backbone_norm_weight)`。漏掉时 hidden norm 100.38 vs 93.20、残差首步 cos 仅 0.728；补上后 0.999955。
3. **Qwen3 q_norm/k_norm**：背骨在 q_proj/k_proj 后、RoPE 前对每 head 128 维做 RMSNorm，初版漏掉导致 hidden_norm 78 vs 95。
4. **golden 脚本 `text` 维度**：`proj` 输出 `[1,1024]` 需 `unsqueeze(1)` 后才取 `[0,0]`，否则广播成标量污染逐层参考。
5. **官方残差头为随机采样**：`residual_group_temperatures=[0.3,0.3,0.3,0.2,0.2]`，板端目前用 greedy argmax，codes 不应逐位比对，应比对 logits/概率与首步 hidden。
6. **hdc 同名推送**：对已存在文件推送有时不覆盖，须用新文件名并核对 md5；同命令 `scp` + 编译可能取到旧源码，应分开执行并 grep 二进制确认。

## 剩余工作（RTF 4.025 → < 1）

1. Talker 148 个 FP16 子图改为 W8A8（参考 Thinker W8A8 单 GEMM 0.96 TOPS），或合并 15 个残差预测头为单个大投影减少 NPU 提交次数；
2. Codec 改用混合量化（仅量化大 Conv/Linear，保留 SnakeBeta/转置卷积 FP16），避免全局 W8A8 的 cos 0.895 退化；
3. 接入真实多帧 E6 隐藏态流与 PC 音频播放缓冲，实现流式分句输出。
