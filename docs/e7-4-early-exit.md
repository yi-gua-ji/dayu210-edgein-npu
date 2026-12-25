# E7.4：语义决策提前输出与跳过 LM Head

日期：2026-12-25
基线：GitHub `f0b4c45`
环境：DAYU210 / RK3588S，`CORE_0` 单核（规避 E7.1.1 多核故障）

## 结论

**已在前 13 层（0..12）完成后实现真实 DecisionHead 提前输出，并在"继续听"分支跳过 LM Head**：

- 决策延迟 **92.7～105.5 ms**，比完整 token 的 228 ms 提前约 **134 ms（59%）**；
- 跳过 LM Head 后单步降至 **173.0～176.6 ms**（省约 **53 ms，23%**）；
- 正常决策路径的 token 序列与未启用 E7.4 完全一致（`100 → 198 → 220 → 7061 → 220`），主干计算无回归；
- 后 11 层（13..23）在同一 token 内同步补算，GDN 状态、conv 历史与 KV Cache 保持完整，无并发状态一致性风险。

## 一、实现

- `src/e73_decision.h`：E7.3 已与 PyTorch 对齐（logits maxdiff 4.2e-7）的 DecisionHead 纯 CPU 推理；
- `src/e5_autoregressive.c` 新增 `E7_EARLY_EXIT=1`、`E7_DEC_DIR=<dir>`、`E7_DEC_FORCE_LISTEN=1`（仅用于跳过分支基准测试）：
  - 维护 3 个时间点的 `[8,10,12]` 层隐藏态环形缓冲（suffix / last_audio / first_audio）；
  - 第 12 层残差后组装 `hidden[3][3][2048]`，调用 `dec_run` 得到 3 类概率与动作（`answer` / `listen` / `ignore`）；
  - `listen` 分支跳过 32 分片 LM Head，以合法伪 token 推进；其他分支正常执行 LM Head 生成；
  - 无论决策结果，13..23 层始终补算，保持全部会话状态完整。
- 决策权重：`e5-ar/decision/` 下 10 个裸 float32 文件（2.3 MB），由 `e73_data` 导出。

## 二、板端实测（8 token，start=100，单核）

| 运行模式 | 决策延迟 | 完整单步耗时 | 跳过 LM Head 单步 | token 序列 |
|---|---:|---:|---:|---|
| 正常 `E7_EARLY_EXIT=1` | 92.7～105.5 ms | 228.3～247.9 ms | — | `198→220→7061→220`（与基线一致）|
| 强制 `listen`（`E7_DEC_FORCE_LISTEN=1`） | 93.6～104.8 ms | — | **173.0～176.6 ms** | 合法推进 `101..108` |

决策概率随隐藏态变化，具备区分度：例如 step 0 `ignore=0.3780`、step 2 `answer=0.6553`、step 5 `listen=0.3702`（强制 listen 轮）。

## 三、修复过程

1. `e73_decision.h` 中 `pf` 行索引误乘 `2*DHID` 导致越界 SIGSEGV，改为 `pf[t*DL+l]`；
2. `skip_lm` 分支的 `cur_tok` 被循环末尾 `cur_tok=best` 覆写为 -1，改为直接设置 `best` 为合法推进 token；
3. `else` 块内 `int best=0` 遮蔽外层 `best`，去掉多余声明。

## 四、限制与下一步

- 当前声学状态 8 维与 silence/since_play 为合成中性输入，3 个时间点由相邻 token 近似，因此决策概率仅验证数值通路与延迟，**真实语义决策需接入音频流与声学前端概率**；
- 为规避 E7.1.1 的 RKNPU 多核故障，实验限定 `CORE_0`；若需更低延迟，可在驱动修复后把"后 11 层后台补算"与决策输出真正异步化；
- 下一步：向 Rockchip 提交 `rk_repeat.c` 最小复现并等待用户态库；驱动修复后再做真实音频前端 + DecisionHead 分类边界一致性验收。
