# E8.12：原生语义全双工对话演示视频

## 产物

`out/edgein_duplex_demo.mp4`（23.92 MB，1280×720，30 fps，36 s，MPEG-4），由 `src/e812_demo_video.py` 在 chunge 上用 PIL 逐帧绘制、OpenCV 编码生成。

## 演示内容

三段仿真对话，覆盖完整交互闭环：

1. **正常问答**：真人「你好，今天天气怎么样？」→ 声学编码 343.5 ms + Thinker 前 8 层 270 ms + DecisionHead ~100 ms → `[speaking → answer]` → Prefill 与原生语音输出（三核流水 RTF 0.939）。
2. **播放中语义打断**：模型朗读中 `PLAYBACK_START` → 真人「等一下，换个话题」→ `PLAYBACK_STOP` → 决策 `yield → listen`，停止朗读 → 「好的，已停止朗读，我在听。」
3. **切换新话题**：真人「给我讲个笑话」→ `answer` → 流式语音回答。

## 数据来源与口径

- **仿真部分**：对话文本、时间戳编排、声学概率条为演示脚本（概率量级参照 E7.6 真实语音 mel 的 `[0.9235, 0.0118, ...]` 与 E8.11 工作点）。
- **实测部分**：各阶段耗时（`docs/e7-4-early-exit.md`、`e7-6-official-live.md`、`e8-11-rtf-below-one.md`）、三核分工占比、RTF 0.939 / 首帧音频 161 ms，以及底部滚动的 PCM 波形均取自板端真实文件 `out/e84_pcm.wav`（24 kHz、15360 samples、8 帧）。

## 配音版本（有声）

`out/edgein_duplex_demo_voiced.mp4`（24.24 MB，36 s，1280×720，MPEG-4 视频 + AAC 24 kHz 单声道音频）。

第一版无声的原因是 `cv2.VideoWriter` 只写视频轨，不支持音频；且板端 `e84_pcm.wav` 仅 0.64 s，不足以给整段对话配音。现由 `src/e812_demo_audio.py` 使用 `edge-tts` 神经网络中文语音合成 7 段台词（真人 `zh-CN-YunxiNeural`，模型 `zh-CN-XiaoxiaoNeural`），经 `imageio-ffmpeg` 的静态 ffmpeg 以 `-c:v copy` 混入 AAC 音轨，并在 t=14.0 s 截断模型朗读以模拟 `PLAYBACK_STOP` 打断。

**替换为用户真人录音**：把录好的单声道 wav（16 kHz 或 24 kHz 均可）放到 `~/edgein/audio/<key>.wav`，再执行 `python3 src/e812_demo_audio.py` 即可自动优先使用录音：

| key | 时间 | 角色 | 台词 |
|---|---:|---|---|
| `u1` | 0.4 s | 真人 | 你好，今天天气怎么样？ |
| `m1` | 4.4 s | 模型 | 你好！我这边暂时看不到实时天气，不过可以帮你查预报或安排日程。 |
| `m2` | 12.0 s | 模型（朗读中，14.0 s 被打断） | 另外今天适合出门，我还可以帮你… |
| `u2` | 14.0 s | 真人打断 | 等一下，换个话题 |
| `m3` | 16.5 s | 模型 | 好的，已停止朗读，我在听。 |
| `u3` | 22.2 s | 真人 | 给我讲个笑话 |
| `m4` | 25.8 s | 模型 | 为什么程序员总穿格子衬衫？因为他们喜欢在代码里找 bug，也喜欢被 bug 找。 |

## 重新生成

```bash
# 在 chunge 上（需中文字体 ~/edgein/fonts/msyh.ttc 与 out/e84_pcm.wav）
cd ~/edgein && python3 src/e812_demo_video.py      # 画面
cd ~/edgein && python3 src/e812_demo_audio.py      # 配音 + 混流
```
