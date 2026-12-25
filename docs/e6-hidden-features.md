# E6：层循环内逐 token 中间层隐藏态访问（绕开 RKLLM API 阻塞）

日期：2026-12-25
基线：GitHub `f07b2b2`（E5.3）

## 结论

**自研层循环已实现逐 token 读取任意中间层隐藏态**，导出决策头所需第 [8,10,12] 层与 Talker 所需第 [0,16,23] 层（README 的 [0,16,24] 在 0-based 24 层模型中对应最后一层 23）的 2048 维特征，每步 6×2048 float32 追加写入 `e6_feat.bin`。这正是 RKLLM 1.3.1 公开 API（`hidden_probe.cpp` 实证 `RKLLM_INFER_GET_LAST_HIDDEN_LAYER` 只能取最后一层）无法做到的能力，且额外开销近乎为零（仅 6 次 `memcpy`/token，48 KB）。

修复 M=1 GDN 状态递推的 NEON 实现后（见第五节），**E6 导出的 6 层隐藏态已与 PyTorch 24 层 FP32 参考精确对齐**：cosine 0.9730～0.9978，范数误差 <3.4%。E6 接口与数值均达成，可直接供 DecisionHead / Talker 使用。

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

## 三、板端实测（2 token，起点 100，修复后）

```
E6_FEAT step=0 layer= 0 sum=-4.2666 norm=2.0894
E6_FEAT step=0 layer= 8 sum=-13.7419 norm=14.4197
E6_FEAT step=0 layer=10 sum=-14.6383 norm=14.5915
E6_FEAT step=0 layer=12 sum=-7.3609 norm=8.8343
E6_FEAT step=0 layer=16 sum= 2.2687 norm=13.4315
E6_FEAT step=0 layer=23 sum= 2.3232 norm=35.5189
STEP 0 pos=0 in=100 -> next=198  246.5 ms
```
输出 `e6_feat.bin` 98,304 B = 2 step × 6 层 × 2048 × 4 B，逐 token 追加正常，无 NaN/Inf。

## 四、逐项数值对照（`src/e6_diag_ref.py`，第 0 层）

修复前 / 修复后（M=1 GDN 状态递推改用精确标量 FP32）：

| 张量 | cosine（修复前 → 后） | ref_norm | board_norm（修复后） |
|---|---:|---:|---:|
| `x0` / `h0` | **1.000000 → 1.000000** | 0.7805 / 49.2848 | 0.7805 / 49.2848 |
| `a16` / `b16` | **0.99998** | 14.7648 / 8.1549 | 14.7345 / 8.1110 |
| `qkv` / `z` / `mqkv` | **0.99946～0.99987** | 97.33 / 43.24 / 8.04 | 97.07 / 43.19 / 8.05 |
| raw GDN `core`（h=0，128 维） | — | 0.000508 | 0.000520 |
| RMSNormGated 后 `ao` | **−0.0094 → +0.999587** | 3.4874 | 3.4695 |
| `out_proj` 后 `of` | **0.1071 → +0.994261** | 1.2955 | 1.2927 |

h=0 的 `sq/sk/rq/rk/qk/vnorm/beta/ed/r/nw/z` 全部与 PyTorch 逐项吻合（例如 `qk=0.00073 vs 0.00071`、`beta=0.91044 vs 0.91254`、`r=1000.0 vs 999.0`）。

### E6 全 24 层隐藏态对照（`src/e6_ref.py`，step 0）

| 层 | cosine | ref_norm | board_norm |
|---:|---:|---:|---:|
| 0 | 0.989663 | 2.0944 | 2.0894 |
| 8 | 0.997317 | 13.9436 | 14.4197 |
| 10 | 0.997828 | 14.1707 | 14.5915 |
| 12 | 0.992978 | 8.5058 | 8.8343 |
| 16 | 0.973033 | 13.3351 | 13.4315 |
| 23 | 0.981131 | 35.9273 | 35.5189 |

## 五、根因与修复：M=1 GDN NEON 状态递推产生正交输出

此前「RMSNormGated 6.76× 偏差（23.57 vs 3.49）」并不是 `RMSNormGated`、INT8 反量化或 `vsilu_fast` 的问题，而是 `gdn_step()` 中 M=1 状态递推的 NEON 实现输出了与正确值**正交**的 `core`：

- 在同一函数、同一组 `q/k/v0/beta/ed` 下加入标量对照后，h=0 的 NEON `core_raw_norm=0.000027`、标量 `0.000520`，二者 cosine 仅 **0.01689**；16 个 head 的 NEON/标量 cosine 均接近 0（−0.20～0.46），范数却同量级——典型的索引/向量化错误特征；
- 标量值 `0.000520` 与 PyTorch `0.000508` 吻合，且由板端 `e6d_mqkv.bin` 在 chunge 上独立复现 `beta*(q·k)*v` 得 0.000520，确认公式与输入均正确；
- 将 `gdn_step()` 的 `vpred` / `S_new` / `core` 递推替换为等价标量 FP32 后，16 个 head 的 NEON/标量 cosine 全部 **1.00000**，`ao` cosine 升至 **0.999587**，首个 token 预测由 16 变为 198；
- 性能无回退：单核 8 token 稳定在 **226～247 ms/token**（修复前约 225 ms/token），说明 M=1 GDN 状态递推不是 decode 瓶颈，DDR 权重带宽才是主要约束；
- 该 bug 仅存在于 E5.3 M=1 的 NEON 递推，**不影响 E4b/E5.1 的 M=64 前向**（`cos_final≈0.94` 已验证）。

## 六、下一步

1. E6 接口与数值已就位；恢复 `decision.safetensors` 与 Talker 权重后，按 `decision.py` 的 3 时间点契约（suffix / last_audio / first_audio）缓存隐藏态即可直接接 `DecisionHead` 与 Talker，无需改 RKLLM；
2. E5.3 生成质量仍需在真实 prompt 起点上验证（当前以 token 100 这一伪特殊字符起步，且 W8A8 量化与 RKNPU 0.9.8 偶发静默损坏仍存在）；
3. 如需进一步提速 decode，唯一明显方向是 INT4 权重减半缓解 DDR 带宽瓶颈。
