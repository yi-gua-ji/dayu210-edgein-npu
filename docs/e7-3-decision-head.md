# E7.3：Decision Head 离线实现与 PyTorch 数值对齐

日期：2026-12-25
基线：GitHub `10b63e5`
权重：`D:/BME/EdgeIN/PC/model/decision.safetensors`（2,392,224 B，已同步到 chunge `bf16/decision.safetensors`）

## 结论

**Decision Head 已在纯 CPU 上完成权重解析、前向实现与 PyTorch 逐元素对齐**：从 E6 导出的 3 层隐藏态经 `position_features` → 6 个 4096→24 投影 → `154→48→6` mixer → 温度缩放 softmax，C 与 PyTorch 的 logits 最大误差 **4.2e-7**、概率最大误差 **9e-8**，`position_features` 最大误差 **9.54e-6**。推理耗时 <1 ms，可在第 12 层后直接给出决策，与 E7.4 的 Early Exit 天然契合。

## 一、模型契约（`edgeinstant/runtime/decision.py` + `bf16/config.json`）

- `duplex_config.decision.architecture`：`layers=[8,10,12]`、`projection=24`、`hidden=48`、`silence_cap=80`、`playback_cap=50`；`trigger=0.55`、`minimum_answer=0.548`、`playback_trigger=0.7`。
- 决策头输入为 3 个决策层 × 3 个时间点（suffix / last_audio / first_audio）× 2048 维隐藏态；`position_features` 取前两个时间点 `candidates`，输出 `cat(rms_norm(candidates), rms_norm(candidates - first_audio))`，每 tap 4096 维、共 6 个 tap。
- 权重清单：`projections.0..5.weight [24,4096]` / `.bias [24]`；`mixer.0.weight [48,154]` / `.bias [48]`；`mixer.2.weight [6,48]` / `.bias [6]`；`temperature [2]`。由 `154 = 6×24 + acoustic_width + 2` 反推 `acoustic_width=8`。
- 状态预处理：前 8 维声学量直传，silence 取 `log1p`，since_play 除以 `playback_cap=50`。
- 动作表：`ACTIONS = (("answer","listen","ignore"), ("yield","continue","ignore"))`，按 `playing` 选择行。

## 二、实现

- `src/e73_decision_ref.py`：加载 `decision.safetensors` 与 `DecisionHead`，用板端 `e6_feat.bin` 的决策层 `[8,10,12]` 构造 3 个时间点输入，导出 `hidden.bin` / `pf.bin` / `state.bin` / `logits{0,1}.bin` / `probs{0,1}.bin` 与裸权重。
- `src/e73_decision.c`：纯 C 实现 `rms_normalize` / `position_features` / 6×Linear(4096→24) / 状态变换 / Linear(154→48)+GELU(精确 erf) / Linear(48→6) / 温度缩放 softmax，在 chunge 上 gcc 编译运行。

## 三、板端 E6 特征上的离线对齐结果

| 项目 | 数值 |
|---|---|
| `position_features` maxdiff | 0.00000954 |
| `logits` playback=0 maxdiff | 0.00000042 |
| `probs` playback=0 maxdiff | 0.00000009 |
| `logits` playback=1 maxdiff | 0.00000012 |
| `probs` playback=1 maxdiff | 0.00000003 |
| playback=0 logits / probs | `[-0.261199, 0.135367, 0.501075]` / `[0.232444, 0.324957, 0.442599]` |
| playback=1 logits / probs | `[-0.021510, -0.074534, 0.778979]` / `[0.226466, 0.213278, 0.560256]` |
| `choose_action`（合成声学状态） | `ignore` / `ignore` |

注：当前声学状态 8 维与 silence/since_play 为中性合成输入，3 个时间点由 E6 相邻 step 近似，因此上述概率仅用于验证数值通路与动作映射，**不代表真实语音语义决策**。真实决策需接入音频流与声学前端概率。

## 四、下一步（E7.4）

- 在层循环中前 13 层（0..12）完成后立即调用本决策头输出决策，第 13..23 层在后台补算以维持完整 GDN / conv / KV 状态；
- 仅"继续听"分支可跳过 LM Head（省 24 ms/token，约 22% decode 时间）；
- 决策特征对 W8A8 与 RKNPU 漂移的敏感度，需在 E7.1.1 驱动修复后再做真实分类边界一致性验收。
