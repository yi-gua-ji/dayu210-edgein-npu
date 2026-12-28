# E8.13：视觉 + 语音全双工演示视频

## 产物

`out/edgein_duplex_vision_demo.mp4`（28.48 MB，36 s，1280×720，30 fps，MPEG-4 视频 + AAC 24 kHz 单声道中文配音）。

脚本：`src/e813_vision_demo_video.py`（画面）、`src/e813_vision_demo_audio.py`（配音与混流）、`src/vision_latency_probe.c`（视觉塔板端耗时探针）。

## 演示内容

三场景展示「看 + 听 + 说」全双工：

1. **视觉问答**：真人看着桌面问「桌上这杯是什么？」→ 视觉塔编码 → 64 visual tokens 与声学状态融合 → 决策 `answer` → 回答「这是一杯咖啡，旁边还有一本笔记本。」+ 语音。
2. **播放中视觉焦点切换与打断**：模型朗读中 `PLAYBACK_START` → 真人打断「等一下，换个话题，屏幕上的字是什么？」→ `PLAYBACK_STOP` 截断朗读 → 视觉焦点切到屏幕 → 决策 `answer` → 回答屏幕文字。
3. **纯语音话题**：真人「给我讲个笑话」→ 决策 `answer` → 语音回答。

画面包含仿真摄像头视图（256 patch 网格 + 焦点框）、声学概率、DecisionHead 动作、三核 NPU 分工、实测 KPI 与板端 PCM 波形。

## 板端视觉塔实测

`src/vision_latency_probe.c` 在 DAYU210 上实测 `vision_256.rknn`（FP16，`CORE_0`，20 次）：

```text
IN  [256, 1536]  FP16 (786432 B)
OUT [64, 2048]   FP16 (262144 B)
VISION-PROBE core=0 iters=20 median_ms=761.10 min_ms=759.88 max_ms=762.27
```

即 256×256 图像经 patch embedding 后送入视觉塔，板端编码 **761.10 ms/帧**，输出 64 个 visual tokens。

## 口径与现状

- **仿真部分**：摄像头画面（程序绘制）、对话文本、时间戳编排、声学概率条。
- **实测部分**：视觉塔 761.10 ms、声学 613 ms、早出决策 92.7～105.5 ms、Talker 首帧 70.7 ms、原生语音 RTF 0.939 / 首帧音频 161 ms、PCM 波形。
- **系统现状**：视觉塔目前仍是 P1 阶段的独立 RKNN + RKLLM 看屏问答链路（`vision_llm_server_ch`），尚未接入自研全双工 Runtime；真正的板端「视觉 + 语音」联动需要把 64×2048 visual tokens 接入 E6/E7 隐藏态与常驻服务，并解决视觉塔 761 ms 与语音 613 ms 的 NPU 错峰调度。

## 替换真人录音

把单声道 wav 放到 `~/edgein/audio/v_<key>.wav` 后执行 `cd ~/edgein/src && python3 e813_vision_demo_audio.py`：`v_u1`（桌上这杯是什么？）、`v_m1`（咖啡回答）、`v_m2`（朗读中被打断句）、`v_u2`（打断并切视觉焦点）、`v_m3`（屏幕文字回答）、`v_u3`（讲个笑话）、`v_m4`（笑话回答）。
