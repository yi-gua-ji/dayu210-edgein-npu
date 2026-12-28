# E8.14：iPhone Duo 官方宣传片版视觉+语音全双工演示

用户要求把演示画面换成 Apple iPhone Duo 官方宣传片，对话全部围绕宣传片本身（不再问天气/讲笑话）。DAYU210 板借出期间在 chunge 上完成渲染与配音，板端时序沿用 E8.11/E8.13 实测数据。

## 成片

`out/edgein_iphone_duo_duplex_demo.mp4`（32.75 MB，1280×720，30 fps，36 s，MPEG-4 + AAC 160 kbps）。

- 画面：Apple 官方 `iphone-duo-product-tpl-cn-2026` 1280×720 HLS 流，通过 `src/e814_iphone_duo_demo_video.py` 的 `promo_time()` 映射到三段演示场景：
  - `0–14 s` → 宣传片 `0–14 s`（外屏 → 展开 7.6 英寸内屏）
  - `14–23 s` → 宣传片 `80–89 s`（5 级钛金属超精密铰链特写，对应真人打断后切换视觉焦点）
  - `23–36 s` → 宣传片 `94–107 s`（A20 Pro 大屏游戏画面）
- HUD：半透明声学概率条、DecisionHead 动作、NPU 三核分工、实测 KPI、16×16 patch 网格与视觉焦点框、板端 PCM 波形，均叠加在宣传片之上。
- 音轨：`src/e814_iphone_duo_demo_audio.py` 把官方普通话音轨按同一 `promo_time()` 对齐并以 0.07～0.14 增益作为背景（对话时 ducking），叠加 `edge-tts` 中文配音；t=14.0 s 真人打断处截断模型 `PLAYBACK_STOP`。

## 对话脚本

| 时间 | 角色 | 台词 |
|---:|---|---|
| 0.4 s | 真人 | 这段视频里展示的是什么手机？ |
| 4.4 s | 模型 | 这是 Apple 首款可折叠 iPhone，叫 iPhone Duo。展开是 7.6 英寸内屏，闭合还有 5.4 英寸外屏。 |
| 13.0 s | 模型（朗读中） | 它的超精密铰链由一百多个组件构成… |
| 14.0 s | 真人打断 | 等一下，画面里现在展示的是什么？ |
| 16.5 s | 模型 | 是 5 级钛金属铰链的特写，展开时支撑屏幕保持平整。 |
| 23.0 s | 真人 | 那它用的是什么芯片？ |
| 25.0 s | 模型 | 搭载 A20 Pro，2 纳米制程，配 VC 均热板和双电池系统，内屏视频播放最长 31 小时。 |

真人录音可放 `~/edgein/audio/d_<key>.wav` 覆盖 TTS，key 见表下说明与 `docs/RECOVERY.md`。

## 口径与素材

宣传片原片归属 Apple，仅作本地演示素材，不入库；重建 HLS 下载命令见 `docs/RECOVERY.md` 第 4 节。对话文本、时间戳编排与概率条为仿真；视觉塔 761.10 ms、声学 613 ms、早出决策 ~100 ms、语音 RTF 0.939 / 首帧 161 ms 与 PCM 波形均为 DAYU210 实测。视觉塔尚未接入自研全双工 Runtime，当前仍是独立 RKNN + RKLLM 看屏问答链路。
