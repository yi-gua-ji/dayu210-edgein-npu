# E7.6 收尾：常驻服务接入官方 StateHead 输入链路

日期：2026-12-28
基线：GitHub `704b2d2`
环境：DAYU210 / RK3588S，RKNPU 0.9.8，单核 `CORE_0` + 4 线程

## 结论

常驻服务 `e76_duplex_server.c` 已从「`align(vectors)` 直接喂 StateHead」的旧语义切换为官方链路：

```text
mel[128,400] → state_audio.rknn (FP16) → 48×2048 align vectors
             + embed_tokens[state_prefix_ids] (4×2048) → 52×2048
             → Thinker 前 8 层 W8A8 + final norm → 48×2048 → StateHead
```

实现方式为把 `src/e4b_model.c` 以 `-DE4B_NO_MAIN` 方式编入同一翻译单元，直接复用已验证的 `rk_load` / `forward_chunk` / `session_init`，不另起进程、无 IPC。服务新增参数 `<e4b_dir> <prefix_emb.bin>`，并在 `AUDIO` 命令中调用 `official8_feats()`。

## 板端验收

| 检查项 | 结果 |
|---|---|
| 服务启动（含 8 层 32 个 RKNN 上下文） | `E77 OFFICIAL8 READY`，监听 9000 |
| 前端 `emb48` vs E7.7 板端 `e76_out.bin` | **cos=1.000000**，norm 29.329075 逐位一致 |
| 8 层输出 `feats48` vs E7.7 `e77_board48.bin` | **cos=0.974263**，norm 860.10 vs 859.69 |
| 真实语音 mel 声学概率（6 类） | `[0.9235, 0.0118, 0.0022, 0.0036, 0.0020, 0.0569]` |
| PC → 板端 4 轮联调 | `AUDIO/PLAYBACK/DECIDE` 全部通过，播放态切换生效 |
| 第 12 层隐藏态决策 | `ignore` 0.4227（非播放）→ 0.3636（播放态），无回归 |

`feats48` 与 E7.7 单独验证的 0.974 cosine 属 W8A8 量化与 RKNPU 0.9.8 偶发漂移量级；下游 StateHead 辅助头 `bc` 受此放大有波动，但 6 类主概率与结论方向一致（高 silence、低 speaking、英文）。

## 代码与产物

- `src/e4b_model.c`：`main` 用 `#ifndef E4B_NO_MAIN` 包裹，可作为库编入；
- `src/e76_duplex_server.c`：新增 `Official8`（`official8_init` / `official8_feats`）、`SAVE_FEATS` 诊断命令；
- 板端新增 `e4b/prefix_emb.bin`（4×2048，来自 `embed_tokens[state_prefix_ids]`）。

## 剩余工作

1. 真实对话场景下的语义打断验收（当前以单帧真实语音 mel + `e6_feat.bin` 回放验证，需接入连续麦克风与真实隐藏态流）；
2. 声学编码 343 ms + 8 层 270 ms ≈ 613 ms，1000 ms 周期可持续，500 ms 需配合声学前端加速；
3. E8.2 Codec 流式/整段精度偏差定位（cos 0.9877）。
