# E8.4：Talker 板端移植与 E6 隐藏态接入（主干对齐）

日期：2026-12-28
环境：chunge（导出/参考）、DAYU210（RKNPU 0.9.8 / `CORE_0`）

## 结论

Talker 已拆分为 **148 个 M=1 FP16 RKNN 投影子图（639.1 MB，NPU）+ CPU 有状态算子**（Qwen3 RMSNorm / q_norm / k_norm、RoPE、GQA SDPA、KV cache、残差组采样），板端首帧用 E6 真实 6144 维特征（层 0/16/23 拼接）跑通。

主干 12 层与 PyTorch 参考**逐层对齐到 cos 0.999995**，首帧 `q0=1995` 与 golden 一致；残差预测器 16 个 codes 尚有偏差（2/16 匹配），待继续定位。

## 导出与实现

- `src/e84_talker_export.py`：从 `model-duplex.safetensors` 反量化 148 个 `int8_scale` 后，为每个 2D Linear 导出 M=1 FP16 RKNN 子图，并导出 82 个 CPU 侧权重（norms、16 个 codebook embedding、prefix、codec_bos）。
- `src/e84_talker_step_ref.py` / `src/e84_layer_dump.py` / `src/e84_attn_debug.py`：chunge 侧单步参考与逐层/逐算子 golden。
- `src/e84_talker.c`：逐 token 投影 + **每层独立 KV cache**（`Cache C[12]`、`RC[2]`），Qwen3 注意力（16 q / 8 kv、head_dim 128、RoPE θ=1e6、q_norm/k_norm）、5 组残差 RVQ 预测。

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
| `q0` | 1995 = 1995 | — |

## 关键坑

1. **12 层共享 Cache**：初版 `Cache C` 被 12 层共用，`len` 与 KV 缓冲互相覆盖，导致 L0 attention 从 head 2 起偏差、softmax 出现 109 个权重。改为 `Cache C[NL]` 与 `RC[2]` 每层独立后全部对齐。
2. **Qwen3 q_norm/k_norm**：背骨在 q_proj/k_proj 后、RoPE 前对每 head 128 维做 RMSNorm，初版漏掉导致 hidden_norm 78 vs 95。
3. **Qwen3Model 已含 final norm**：`last_hidden_state` 已归一化，C 侧不可重复做 `backbone.norm`。
4. **golden 脚本 `text` 维度**：`proj` 输出 `[1,1024]` 需 `unsqueeze(1)` 后才取 `[0,0]`，否则广播成标量污染逐层参考。
5. **hdc 同名推送**：对已存在文件推送有时不覆盖，须用新文件名并核对 md5；同命令 `scp` + 编译可能取到旧源码，应分开执行并 grep 二进制确认。

## 剩余工作

1. 定位残差预测器 16 codes 的偏差（主干 hidden 已精确，重点核对 `ResidualPredictor` 的 5 组 mask / 位置 / heads 映射）；
2. 将 16 codes 送入已验证的 Codec FP16 RKNN（cos 0.999945），打通板端 Talker → Codec → PCM；
3. 评估 148 个子图的总加载时间与单帧延迟，决定是否将大投影改 W8A8 提速。
