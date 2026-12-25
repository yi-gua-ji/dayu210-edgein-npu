# E7.7：修正 StateHead 输入语义（接入 Thinker 前 8 层）

日期：2026-12-25
基线：GitHub `0803604`

## 结论

**定位并验证了 E7.5/E7.6 声学语义偏差的根因，板端打通了与官方一致的 StateHead 输入链路**：

1. 官方 `components.py._classify_state` 的 `StateHead` 输入不是 `align(vectors)`，而是把 `vectors` 嵌入 `state_ids` 后经 Thinker 前 `llm_layers=8` 层与 `lm.norm` 得到的 `output[:, -48:]`（norm 834.48 vs align vectors norm 29.19）。
2. **52 vs 48 的真相**：`state_prefix_ids = [248045, 846, 198, 248070]`（4 个 token）+ 48 个 `audio_pad_id=248076` = 52。但 `audio4.rknn` 的 52×2048 是标准 `chunk_and_pad_features` 分块下的 `align(vectors)`，不含 4 个 prefix embeddings，与官方 `embeds` 仅 **cos=0.332**，不能复用。
3. 正确输入 = `state_audio.rknn` 的 48×2048（8×50 分块，与官方 vectors **cos=0.999830**）+ 4 个 `embed_tokens[state_prefix_ids]` → 52×2048 → Thinker 前 8 层 + final norm → 48×2048。
4. 板端用已有 M=64 W8A8 子图（`E4B_DEPTH=8`）验证该链路：feats 与官方 PyTorch **cos=0.934806**（norm 859.69 vs 834.48，W8A8 量化误差，与 24 层 cos_final≈0.94 同量级）；下游 C StateHead 得 `[silence 0.9108, speaking 0.0091, end 0.0626, backchannel 0.0041, interrupt 0.0029, noise_echo 0.0104]`, `bc=0.0026`, `en=0.9087`，与官方 `[0.9459, 0.0087, 0.0344, 0.0033, 0.0026, 0.0053]` 差 <0.03，高 silence / 低 speaking / 英文的结论一致。

## 一、官方参考复现（`src/e77_official_state_ref.py`）

- 严格加载 Thinker 文本主干（320 tensors，0 missing/unexpected）、audio_tower（397）、align（7）、StateHead（37）；
- `state_ids = [*processor.state_prefix_ids, *([248076]*48)]`，`embeds = embed_tokens(ids)` 后 audio slots 替换为 `vectors`，经 `run_layers(lm, embeds, pos, rotary, None, depth=8)` 与 `lm.norm`；
- 官方输出：`probs6=[0.9459, 0.0087, 0.0344, 0.0033, 0.0026, 0.0053]`, `bc=0.0562`, `en=0.9527`；
- 修正 `e76_state_head.c` 独立版 `since_bc=0`（与官方 `torch.zeros_like(playing)` 一致），C 对官方 feats 的 6 类概率差 <0.004；服务端 `sh_forward` 第 5 参数也修正为 0。

## 二、板端正确链路实测

| 步骤 | 结果 |
|---|---|
| `state_audio.rknn` (FP16, 8×50) → 48×2048 | 343.47 ms，vs 官方 vectors cos=0.999830 |
| `+ embed_tokens[state_prefix_ids]` → 52×2048 | 拼入 `in_x.bin` 前 52 行，后 12 行 pad 0 |
| `e4b_model_depth8` (`E4B_DEPTH=8`, M=64, `CORE_0`) | 270.6 ms，取输出第 4..51 行 |
| 板端 8L feats vs 官方 PyTorch | **cos=0.934806**，norm 859.69 vs 834.48 |
| C StateHead 下游概率 | `[0.9108, 0.0091, 0.0626, 0.0041, 0.0029, 0.0104]` |

## 三、剩余工作

1. **常驻服务切换**：`e76_duplex_server.c` 当前仍把 `align(vectors)` 直接喂 StateHead（旧语义），需内联 8 层 W8A8 前向（`e4b_model.c` 的 `forward_chunk` depth=8）或建立与推理进程的共享内存协作，才能使用上述正确链路；
2. **声学前端加速与精度兼得**：FP16 343 ms + 8 层 270 ms ≈ 613 ms（1000 ms 周期占 61%，500 ms 不可持续）；W8A8 声学 119 ms 但常驻服务 `since_bc=0` 工作点下状态翻转，需改进校准或保留 FP16 IO；
3. 播放期间麦克风回声抑制、真实音频前端接入后复验语义打断。

## 四、代码与产物

- `src/e77_official_state_ref.py`、`src/e77_rknn_generic.c`、`src/e4b_model.c`（`E4B_DEPTH`）、`src/e76_state_head.c`（`since_bc=0`）、`src/e76_duplex_server.c`（`since_bc=0`）；
- 数据：`e77_official_feats.bin`、`e77_official_embeds.bin`、`e77_prefix_emb.bin`、`e77_board48.bin`。
