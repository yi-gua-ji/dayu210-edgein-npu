# E9.3：真实 NPU 运行实录视频（带声音）

成片：`out/edgein_real_npu_iphone_duo.mp4`（31 s，1280×720，30 fps，MPEG-4 + AAC 22.05 kHz 单声道，11.09 MB）。

与 `edgein_iphone_duo_duplex_demo.mp4`（仿真编排）不同，本片按 DAYU210 实测时间轴 1:1 回放真实运行记录（见 `docs/e9-2-real-vision-loop.md`）：

| 阶段 | 真实板端输出 |
|---|---|
| 宣传片 3 s 展开帧 → `vision_256.rknn` | VTIME 624 ms；RKLLM prefill 1334 ms / 85 tok，gen 16463 ms / 127 tok |
| 板端回答（真实生成） | 「根据图片中的视觉信息，这部手机是荣耀 V50 Pro……标志性的折叠屏设计……部分折叠状态」 |
| 宣传片 85 s 铰链特写 → `vision_256.rknn` | VTIME 620 ms；RKLLM prefill 1386 ms / 94 tok，gen 8536 ms / 66 tok |
| 板端回答（真实生成） | 「画面中的手机处于闭合（折叠）状态……铰链和连接处采用深色、带有纹理的材质……」 |

模型准确识别「折叠屏」与铰链材质，但型号受 RKLLM 知识截止限制误认成旧机型——这是真实模型输出，片尾已注明。

**声音口径**：配音由 Windows SAPI（Microsoft Huihui Desktop）朗读上述**真实回答文本**，在实测 gen 起点（1.958 s、20.427 s）混入；**不是板端 Talker→Codec 生成的原生语音**，后者将在 E9.4 接入。

脚本：`src/e93_real_npu_video.py`（两端通用，支持 `E93_ROOT`/`E93_FONT`/`E93_F3`/`E93_F85`/`E93_OUT` 环境变量）、`src/e93_real_npu_audio.py`（chunge 上 edge-tts 版本）。本片因 chunge VPN 临时中断在本机渲染，VPN 恢复后可直接用 chunge 的原始干净帧与 edge-tts 重渲。
