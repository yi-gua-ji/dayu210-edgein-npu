# E5 CPU 侧优化与板端 RKNPU 静默损坏发现（2026-12-24）

## 一、CPU 侧优化（`src/e4b_model.c`，提交 `91bbc9b`）

1. **GDN**：`GdnScratch` 复用（消除每 chunk 7 次 malloc）、`A_raw`/`QK`/l2norm 显式 NEON 点积、预计算 `eg[t]` 消除 kcd 中重复指数、状态路径用 `fast_exp`。
2. **full_attn SDPA**：QK 点积与 PV 累加显式 NEON，`scores` 从每 head `malloc` 改为栈上数组。
3. **RMSNorm + INT8 量化融合**（`rmsnorm_quant8` / `rk_run_preq`）：`ln1→qkv`、`ln2→mlp_up` 一遍完成，省去 float 中间缓冲写读。

期间修复的 bug：
- `eg/inv_eg` 技巧在累计衰减极负时下溢为 `0×inf=NaN`，decay/kd 改回按差值求 `fast_exp`
- ARM `vrsqrtq_f32` 在 GCC 11 头文件中不存在，改用标量 `sqrtf` + NEON 累加平方和
- `E4B_QTEST=1` 数值回归通过 0/395 失配（半整数、饱和、非零 zp、5 种 scale、79 元素尾部）

## 二、干净 benchmark 性能收益（中位数，warmup + 3 次）

| 配置 | OLD | NEW | 收益 |
|---|---:|---:|---:|
| M=64 / 64 token | 500.2 ms (128.0 tok/s) | **495.3 ms (129.2 tok/s)** | +0.9% |
| M=256 / 256 token | 1987.3 ms (128.8 tok/s) | **1929.4 ms (132.7 tok/s)** | +3.0% |
| quant（M=256，每 run） | 93.1 ms | **61.9 ms** | **-33.5%** |
| GDN（M=256，ms/层） | 40.139 | 39.446 | -1.7% |
| full_sdpa（M=256，ms/层） | 27.123 | 26.868 | -0.9% |

CPU 侧优化收益有限（3%），符合预期：在 M=256 总耗时中 NPU GEMM 仍占 50.6%、CPU 算子 49.2%，已经接近均衡，单点 NEON 优化空间被压缩。

## 三、关键发现：板端 RKNPU 0.9.8 间歇性静默数值损坏

同一二进制连续 5 次运行 `M=64 verify`，`cos_final` 出现大幅跳变：

| 二进制 | 5 次 `cos_final` |
|---|---|
| `280f012`（会话重构前基线） | 0.9421 / **0.5474** / 0.9113 / 0.9104 / **0.7548** |
| `527987a`（会话版 OLD） | 0.9450 / **0.8550** / 0.9300 / 0.9463 / 0.9440 |
| `91bbc9b`（本轮 NEW） | 0.8948 / 0.9353 / 0.8869 / 0.8709 / 0.8960 |
| `91bbc9b` lazy 模式 | 0.8390 / 0.8854 / **0.6565** / 0.9195 / 0.9438 |

约 20%～40% 的运行出现 `avg_cos` 掉到 0.55～0.87 的静默损坏，且**与二进制版本、全加载/lazy 模式无关**，在最早的 `280f012` 即已存在。这与 P0-D 的 `E RKNN: failed to submit!` 属同一 RKNPU 0.9.8 驱动稳定性问题，只是部分发作不报错、直接返回错误数值。

影响：
- 单次的 `cos_final` 数字不可信，必须多次运行取中位数或加校验/重试；
- 在解决驱动可靠性前，继续扩展 `lm_head` / 自回归生成链路会增加误判风险。

建议：① 升级 RKNPU runtime/driver 或向 Rockchip 提交最小复现（`E4B_QTEST` 之外再加一个 96-subgraph 重复运行校验脚本）；② 推理服务增加双跑一致性校验与失败重试；③ 检查板子供电/DDR 稳定性。

## 四、CPU/NPU 流水重叠可行性结论

单层依赖链为 `ln1 → NPU qkv → CPU attn → NPU o → ln2 → NPU mlp_up → CPU silu → NPU mlp_down → 下一层`，严格串行；GDN 的 4 个 64-token chunk 因 recurrent state 也串行。因此**单序列 prefill 不存在可重叠的独立 CPU/NPU 分支**，无法做真正的流水重叠；只有 batch>1 独立序列或双流推测执行才可能。现阶段不建议为此投入。

## 五、下一步

先解决/规避 RKNPU 静默损坏（多跑取中位数或升级驱动），再进入 E5.1 LM Head W8A8 与 E5.2 M=1 Decode。
