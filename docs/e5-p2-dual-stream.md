# P2：双流交错 batch=2（CPU/NPU 泳道重叠）

日期：2026-12-25
基线：GitHub `0d13f72`（P1）

## 实现（`src/e4b_model.c`）

- `Layer` 增加第二套独立 RKNN 上下文指针 `qkv2/o2/mu2/md2`，`dual` 模式加载 2×96 = 192 个子图上下文（各自独立 `imem/omem/out_f`，避免两线程写同一缓冲）。
- 全局 `g_npu_mu` 互斥锁保护「量化 → `rknn_run` → 反量化」整段（含融合路径 `rmsnorm_quant8 + rk_run_preq`）；CPU 内核（GDN 递推 / SDPA / SiLU / Norm）在锁外执行，两条独立序列因此自然交错，填满对方空闲的泳道。
- 两个 `Session` 各自维护 18 层 GDN 状态 + conv 历史、6 层 KV Cache + RoPE 位置；`DualArg.sid` 选择上下文集合（0/1）。
- 新增 `E4B_DUAL_SEQ=1` 顺序对照开关、`E4B_TRACE=1` 逐层进度追踪。

## 实测（2×64 = 128 token，M=64，`OMP_NUM_THREADS=2`）

| 配置 | 24 层耗时 | 24 层吞吐 | 端到端（+2×LM Head） | `cos_final` |
|---|---:|---:|---:|---|
| 顺序基线（单核，`E4B_DUAL_SEQ=1`） | 1456.8 ms | 87.9 tok/s | 1679.6 ms / **76.2 tok/s** | 0.9411 / 0.9365 |
| **并发双流（单核 `E4B_CORE0=1`）** | **997.6 ms** | **128.3 tok/s（1.46×）** | **1225.1 ms / 104.5 tok/s（1.37×）** | **0.9409 / 0.9414** |
| 并发双流（三核 `CORE_0_1_2`） | 809.6 ms | 158.1 tok/s | 1021.9 ms / **125.3 tok/s** | 0.9334 / 0.9390 |

与 P1 单流 OMP=4 对比：单核端到端 89.7 → 104.5 tok/s（+16.5%），三核 107.7 → 125.3 tok/s（+16.3%）。本次并发双流用 `OMP_NUM_THREADS=2`（两线程合计 4 个 OpenMP 线程，与单流 OMP=4 公平），因此 1.46× 是同 OMP 下干净的重叠收益；净端到端收益较低是因为 LM Head 仍顺序执行两次（212～228 ms）。

精度与单流一致，单核并发 `cos_final` 0.9409 / 0.9414，无 `failed to submit!`。三核并发未出现严重崩坏但数值略低，仍建议以 `E4B_CORE0=1` 为稳定配置——RKNPU 0.9.8 的静默损坏风险在并发提交下需持续用双跑校验监控。

## 调试记录

- 首版 SIGSEGV 源于共享 RKNN 上下文的 `imem/out_f` 竞争，改为双份上下文解决。
- 第二版 SIGSEGV 与并发无关：dual 模式未加载 `ref_final`，warmup 的 `cosine(h, NULL, ...)` 解引用空指针；加载后顺序与并发均正常。
- 教训：`ssh chunge` 命令中带 `|` 的 grep 正则会被 shell 拆分并挂起，一律写服务器端脚本执行。

## 下一步

P3：M=256 批量 + GDN 状态递推压到 ≤10 ms/层 + 分块 SDPA，降低每 token 的 NPU 与 CPU 成本。
