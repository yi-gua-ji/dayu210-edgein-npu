# E8.6：Talker 板端耗时剖析、投影融合与混合量化

日期：2026-12-28
环境：chunge（导出/校准）、DAYU210（RKNPU 0.9.8，`CORE_0`）

## 结论

E8.4/E8.5 原生语音闭环 RTF 4.025 中，**冷启动 148 个 RKNN 上下文占 44.2%（782.5 ms）**；常驻服务预热后稳态 Talker RTF 约 1.73。通过同输入 GEMM 融合（q/k/v、gate/up、15 个残差头）、norm 权重预加载与主干 W8A8 混合量化，稳态 Talker 降至 **RTF 1.26**（`rk_run` 668.9 ms，相对 FP16 融合 950.8 ms 再降 30%）。全量 W8A8 虽把 `rk_run` 降到 506.1 ms，但数值崩坏，不可用。

## 1. 耗时剖析（E8.4 基线，8 帧 / 0.64 s 音频）

在 `src/e84_talker.c` 增加 `E84_PROF` 统计后实测：

| 项 | 耗时 (ms) | 占比 |
|---|---:|---:|
| 总耗时 | 1770.2 | 100% |
| `rknn_run` | 935.6 | 52.9% |
| RKNN 懒加载初始化（116 个上下文） | 782.5 | 44.2% |
| `load_f32` 重复读 norm 权重（1220 次） | 116.5 | 6.6% |
| 其余 CPU（SDPA / RoPE / RMSNorm / 转换） | ~17 | ~1% |
| INT8/FP16 编解码 | 35.2 | 2.0% |

按投影类别（含首次初始化）：`gate_up` 330.0、`qkv` 283.4、`down` 164.9、`o_proj` 133.4、`res_heads` 53.6、misc 5.5 ms。

要点：CPU 侧有状态算子几乎不耗时（~1%），主要开销是 NPU 权重读取与上下文初始化。常驻服务只需预热一次即可摊销 ~580–780 ms 冷启动。

## 2. 同输入 GEMM 融合（E8.6b）

`src/e84_talker_fused_export.py` 导出 29 个融合 FP16 RKNN（346.1 MB）：
- `q_proj + k_proj + v_proj` → 4096 输出
- `mlp.gate_proj + mlp.up_proj` → 2×ffn 输出
- `residual_predictor.heads.0..14` → 30720 输出

`src/e84_talker_fused.c` 同步预加载 28 组 norm 权重。调用次数 2237 → 1225，上下文数 116 → 60。

数值验收（首帧 vs PyTorch golden）：L00 hidden cos `0.999996`、final hidden cos `0.999975`、`rp_last` cos `0.999955`，与 E8.4 基线一致；codes 与基线自第 3 个残差码起有分歧，属 FP16 累积误差下的 argmax 翻转（基线自身后 6 个码即翻转）。

性能：8 帧冷启动 `1576.4 ms`（RTF 2.463），`rk_run` `950.8 ms`；无 profiling 的 8/16 帧差分边际成本为 **600.6 ms / 8 帧（RTF 0.938，指后续帧，不含首帧 10 prefix token 额外开销）**。**合并调用次数本身仅省 ~2% NPU 时间**，因为 M=1 权重读取量未变；收益主要在初始化与文件 I/O。

## 3. W8A8 量化与混合方案（E8.6c）

`src/e86c_talker_w8a8_export.py` 用 PyTorch Talker 真实前向（8 帧）hook 捕获全部 Linear 输入激活，对 56 个主干/残差投影导出 W8A8 RKNN（215.8 MB），敏感头（text_embedding_proj、q0_head、codec_eos_head、res_heads）保留 FP16。

`src/e84_talker_fused.c` 按 `rknn_tensor_attr.type == RKNN_TENSOR_INT8` 自动选择 INT8 编解码（支持 `AFFINE_ASYMMETRIC` 的 scale/zp 与 `DFP` 的 fl）。

下表 `rk_run` 为 `E84_PROF` 分项累计；**后续帧边际耗时以无 profiling 的 8/16 帧墙钟差分为准**（`E84_PROF` 下数千次 `CLOCK_MONOTONIC` 短区间累计偏差与 RKNN 异步提交使分项之和高于真实墙钟，不能用于推算 RTF）。注意该差分对应第 9～16 帧的边际成本；首帧含 10 个 prefix token，逐帧实测约 291 ms，比普通帧多约 234 ms，因此**单轮 8 帧（预热后，含首帧）约 688 ms**，连续多轮摊薄后才是 453.5 ms / 8 帧。

| 方案 | W8A8 范围 | 首帧 eos | hidden_norm | `rk_run` (ms) | 后续帧边际 ms/8帧 | 边际 RTF | 精度 |
|---|---|---:|---:|---:|---:|---:|---|
| FP16 融合 | 无 | 10.0625 | 93.19 | 921.1 | 600.6 | 0.938 | golden cos 0.999975 |
| mix1 | qkv+o（14 层） | 9.8750 | 93.84 | 803.2 | — | — | 可用 |
| mix2 | qkv+o+gate_up（14 层） | 10.0781 | 90.32 | 590.9 | 377.6 | 0.590 | 首帧 hidden cos 0.9955，rp_last 0.8824 |
| **mix3** | **qkv+o+gate_up（主干 12 层）** | 10.2812 | 91.17 | **668.9** | **453.5** | **0.708** | **hidden cos 0.9955，rp_last 0.9981** |
| mix4 | qkv+gate_up（主干 12 层） | 9.2656 | 94.20 | 723.0 | — | — | 可用 |
| 全量 W8A8 | 56 投影 | 110.0 | 217.44 | 506.1 | 372.4 | 0.582 | **崩坏** |

全量崩坏根因：`down_proj` 激活动态范围极大（如残差 L1 `down_proj` 输入 scale 达 457.9），逐 tensor W8A8 步长撑爆；`kl_divergence` 算法更差（hidden_norm 127）。因此 `down_proj` 必须保留 FP16；残差预测器 2 层也保留 FP16 可把 `rp_last` cos 从 0.8824 恢复到 0.9981。**推荐工作点为 mix3**。

板端混合模型目录用符号链接指向 `e84_talker/` 的 FP16 文件，仅替换量化目标；构建脚本模式见 `mix3_setup.sh` 流程，C 端无需按模型切换解码路径。

## 4. 端到端现状与剩余路径

```text
E6 隐藏态 [0,16,23] → Talker mix3 后续帧边际 453.5 ms / 8 帧（单轮含首帧约 688 ms）
  → Codec auto-hybrid 542.2 ms 或 FP16 621.4 ms (8 帧)
  → 0.64 s PCM，连续生成边际 RTF ≈ 1.556（单轮约 1.92；保真 FP16 边际 1.680；首轮冷启动另加 ~530 ms）
```

相对 E8.5 的 RTF 4.025 已降约 61%；**Talker 本身在连续生成时已进入实时区间**，剩余瓶颈主要在 Codec。下一步：
1. Codec auto-hybrid 已完成，见 `docs/e8-7-codec-hybrid.md`（542 ms，cos 0.98685），仍需继续压到 < 186 ms 才能单核端到端 RTF < 1；
2. 常驻服务预热与流式分句播放，把 ~530 ms 冷启动摊销到多轮对话；
3. 多核分工并行见 `docs/e8-10-multicore-pipeline.md`。
