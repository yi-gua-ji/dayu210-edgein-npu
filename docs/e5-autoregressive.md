# E5.3：完整自回归生成闭环（M=1 Decode）

日期：2026-12-25
基线：GitHub `b5757c5`（E5.2 探针）

## 结论

**首次在 DAYU210 上用自研 Runtime 完成从 token ID 输入到下一个 token 输出的完整自回归闭环**：token 查表 → 24 层 M=1 W8A8 前向 → final norm → 32 分片 LM Head INT8 argmax → token 反馈。连续 8 步状态连续、无崩溃，三核稳态 **109 ms/token ≈ 9.2 tok/s**，与 E5.2 探针外推 106.4 ms 高度吻合。

## 一、实现（`src/e5_autoregressive.c`）

- **96 个 M=1 层子图 + 32 个 M=1 LM Head 分片**（`src/e5_decode_export.py` 6 进程并行导出），CPU 算子权重从 `e4b-runtime` 复用。
- **embedding 表 970 MB FP16**（`src/e5_embed_export.py`）用 `mmap(PROT_READ, MAP_PRIVATE)` 只读映射，按需分页（每 token 仅 4 KB），避免 970 MB `malloc` 在 128 个 RKNN 上下文已占约 2 GB 时失败。
- **单步 GDN 精确递推**：从 chunk 算法在 T=1 时严格推导：
  $$v_{\text{pred}} = e^g (k^\top S),\quad v_{\text{new}} = \beta(v - v_{\text{pred}}),\quad S_{\text{new}} = e^g S + k \otimes v_{\text{new}},\quad \text{core} = q^\top S_{\text{new}}$$
  其中 $S$ 为每 head 128×128 状态，配合 conv1d 3-tap 历史与 RMSNormGated；NEON 4 宽实现，单步 <1 ms。
- **单步 full_attention**：q/k l2norm + `(1+w)` + RoPE（位置 `pos`）、k/v 增量写入 KV Cache、因果点积/softmax/PV、per-head gate 乘法。
- **LM Head 32 分片**：直接在 INT8 输出上按 `(p - zp) * sc` 求全局 argmax（P1 的直接 INT8 打分），无 float32 logits 数组。

## 二、连续 8 token 实测（起点 token 100）

| 配置 | STEP 0 | STEP 1～7 稳态 | 吞吐 |
|---|---:|---:|---:|
| 单核 `CORE_0`（稳定） | 244.5 ms | 223.5～271.1 ms（均值 ~230 ms） | **~4.4 tok/s** |
| 三核 `CORE_0_1_2` | 153.9 ms | 109.0～114.2 ms（均值 ~110 ms） | **~9.2 tok/s** |

生成序列（token ID）：
- 单核：`100 → 279 → 12 → 17 → 15 → 22 → 17 → 220 → 16`（tokenizer 解码 `' the-2072 1'`）
- 三核：`100 → 264 → 8 → 15 → 15 → 15 → 15 → 16 → 16`（解码 `' a)000011'`）

三核稳态 109 ms 与 E5.2 探针外推 106.4 ms 仅差 2.6 ms，说明 CPU 单步内核开销极小、decode 完全由 DDR 权重带宽决定。

**数值正确性核验**：`src/e5_step_ref.py` 用 PyTorch 真实 `Qwen3_5GatedDeltaNet.chunk_gated_delta_rule` 对照单步递推公式（64 token），overall cosine = **1.0000038**、逐 token 全部 **1.000000**，证明单步 GDN 公式与 transformers 完全一致。首 token 单核与三核不一致（279 vs 264），与已确认的 RKNPU 三核静默数值损坏一致；输出文本无意义是因为起点 token 100 解码为特殊字符 `�`（`e4b_calib.py` 的伪输入起点），叠加 24 层 W8A8 误差累积（prefill `cos_final≈0.94`），**真实 prompt 下的生成质量仍需单独验证**。

## 三、调试记录

1. **2.06 GB 单 tar 解包失败**：板端 toybox tar 在 970 MB 单文件处中断；改为模型 tar 1.81 GB + `embed_fp16.bin` 裸文件单独 `hdc file send`，板端字节数校验一致。
2. **970 MB `malloc` 失败导致 SIGSEGV**：改用 `mmap` 只读映射。
3. **栈越界 SIGSEGV（AR_TRACE 定位到 L18）**：`gdn_state[18]`/`conv_hist[18]` 按层号 `i` 索引只声明 18 个指针，第 18 个 linear 层 L18 越界；改为 `gdn_state[24]`/`conv_hist[24]`。
4. **并行导出竞态**：各进程校准目录加 PID 隔离，仅导 LM 分片的进程传层号 `none`，避免互删 `.onnx`。
5. **neon 指针类型**：AArch64 GCC `vst1q_f32` 要求 `float*`，不能传 `float32x4_t*`。

## 四、下一步

- 用 PyTorch 单 token 前向核对首 token 数值与生成质量，必要时接 tokenizer 解码文本；
- 若需提升 decode 速度，唯一有效路径是 INT4 权重（LM Head 单独 INT4 可 24→12 ms，全模型理论 ~19 tok/s）；
- 转入 E6：在层循环内直接保存第 [8,10,12] 层决策特征与 Talker 特征，打通原生全双工。
