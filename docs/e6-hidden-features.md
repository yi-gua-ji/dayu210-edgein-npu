# E6：层循环内逐 token 中间层隐藏态访问（绕开 RKLLM API 阻塞）

日期：2026-12-25
基线：GitHub `f07b2b2`（E5.3）

## 结论

**自研层循环已实现逐 token 读取任意中间层隐藏态**，导出决策头所需第 [8,10,12] 层与 Talker 所需第 [0,16,23] 层（README 的 [0,16,24] 在 0-based 24 层模型中对应最后一层 23）的 2048 维特征，每步 6×2048 float32 追加写入 `e6_feat.bin`。这正是 RKLLM 1.3.1 公开 API（`hidden_probe.cpp` 实证 `RKLLM_INFER_GET_LAST_HIDDEN_LAYER` 只能取最后一层）无法做到的能力，且额外开销近乎为零（仅 6 次 `memcpy`/token，48 KB）。

但**数值对照发现 E5.3 M=1 路径仍有一处未解决的 RMSNormGated 偏差**，因此 E6 目前只能证明「接口可达、格式正确」，还不能声明导出的特征已与 PyTorch 精确对齐；详见第五节。

## 一、模型契约（来自 `config.json` 与 `edgeinstant/runtime/decision.py`）

- `duplex_config.decision.architecture.layers = [8, 10, 12]`，`projection=24, hidden=48`，`weights="decision.safetensors"`；
- `DecisionHead` 需要每个决策层的 3 个时间点特征（suffix / last_audio / first_audio），`position_features` 做 RMS 归一化；
- `talker_config.feature_layers` 消费 [0,16,24] 层拼接特征（24 层 0-based 对应 23）；
- **当前发布包 `bf16/model-lm-0.safetensors` + `model-v2m-audio.safetensors` 不含 `decision.safetensors` 与 Talker 权重**，因此无法端到端跑决策头/Talker，只能验证隐藏态读取与接口。

## 二、实现（`src/e5_autoregressive.c`）

- `E6_DUMP=1` 启用捕获，`E6_DUMP_FILE=<path>` 指定追加输出文件；
- 层循环内残差更新 `x = x1 + down` 之后按层号捕获：
  `const int e6_layers[6] = {0, 8, 10, 12, 16, 23};`
- 每步打印 6 层的 `sum / norm` 校验和，并写 `[step][6][2048]` float32 到文件；
- `E6_DIAG=1` 可 dump 第 0 层 11 个中间张量供逐项数值对照。

## 三、板端实测（2 token，起点 100）

```
E6_FEAT step=0 layer= 0 sum=-2.9350 norm=4.5783
E6_FEAT step=0 layer= 8 sum=-4.9646 norm=6.4123
E6_FEAT step=0 layer=10 sum=-4.3738 norm=5.6326
E6_FEAT step=0 layer=12 sum= 0.2119 norm=5.7762
E6_FEAT step=0 layer=16 sum=-6.8192 norm=9.5782
E6_FEAT step=0 layer=23 sum=-15.5641 norm=28.2421
STEP 0 pos=0 in=100 -> next=16  131.3 ms
```
输出 `e6_feat.bin` 98,304 B = 2 step × 6 层 × 2048 × 4 B，逐 token 追加正常，特征 norm 随层递增且无 NaN/Inf。

## 四、逐项数值对照（`src/e6_diag_ref.py`，第 0 层）

| 张量 | cosine | ref_norm | board_norm |
|---|---:|---:|---:|
| `x0` / `h0` | **1.000000** | 0.7805 / 49.2848 | 一致 |
| `a16` / `b16` | **0.99998** | 14.7648 / 8.1549 | 14.7345 / 8.1110 |
| `qkv` / `z` / `mqkv` | **0.99946～0.99987** | 97.33 / 43.24 / 8.04 | 97.07 / 43.19 / 8.05 |
| raw GDN `core` 总 norm | — | 0.0291 | 0.031（16 head 逐项同量级） |
| RMSNormGated 后 `ao` | **−0.0094** | 3.4874 | 23.5746 |

同时 h=0 的 `sq/sk/rq/rk/qk/vnorm/beta/ed/r/nw/z` 全部与 PyTorch 逐项吻合（例如 `qk=0.00073 vs 0.00071`、`beta=0.91044 vs 0.91254`、`r=1000.0 vs 999.0`）。

## 五、遗留问题：RMSNormGated 输出偏差

- 第 0 层输入、投影、conv1d、GDN 状态递推（`src/e5_step_ref.py` 已验证单步公式与 chunk 算法逐 token cosine=1.000000）全部正确；
- 但 RMSNormGated 输出 `ao` 的 norm 比 PyTorch 大 **6.76×**（23.57 vs 3.49），cosine≈0，且导致 E5.3 生成质量差（此前还修复了 conv1d 权重跨步 4 读取的错误）；
- 推理：偏差集中在归一化输出阶段，可能与 M=1 W8A8 子图在极值处的 INT8 反量化或板端 `vsilu_fast` 数值行为有关，需进一步定位；
- 该 bug 属 E5.3 M=1 路径，**不影响 E4b/E5.1 的 M=64 前向**（`cos_final≈0.94` 已验证）。

## 六、下一步

1. 先定位并修复 M=1 RMSNormGated 6.76× 偏差（对照 h=0 归一化后 128 维全部元素与 PyTorch），复验 E6 特征 cosine 与 E5.3 生成质量；
2. 若需完整全双工，还需补齐 `decision.safetensors` 与 Talker 权重，并在层循环中按 `decision.py` 的 3 时间点契约（suffix / last_audio / first_audio）缓存隐藏态；
3. E6 接口本身已就位：恢复权重后可直接接 `DecisionHead` 与 Talker，无需改 RKLLM。
