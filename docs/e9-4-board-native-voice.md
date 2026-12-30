# E9.4：板端真实回答 → E6 隐藏态 → Talker → Codec → 原生 PCM

日期：2026-12-30。目标：把 E9.3 板端 RKLLM 对 iPhone Duo 宣传片的**真实回答**，转成板端原生语音输出，使画面、文字、声音全部由 DAYU210 NPU 真实产生。

## 板端资产恢复

从 chunge 分包（680 MB/片，全部 md5 校验）经 hdc 推送并解包到 `/data/local/tmp/rkllm-npu`：

- `e4b-runtime/`（96 个 M=64 子图）、`e5-decode-m1/`（96 个 **M=1** 子图 + 32 LM Head 分片 + 权重 bin + `embed_fp16.bin` 970 MB）
- `e84_talker_fused_all/`（148 个原始 FP16 子图 + 29 个融合子图 + 82 个 norm/embedding bin，共 177 个 `.rknn`）
- `out/edgein_codec_f1_hybrid.rknn`、`out/edgein_codec_f1_fp16.rknn`、`out/e810_framepar`、`out/e94_thinker`

## 全链路实测（均在 DAYU210 板端）

| 阶段 | 输入 → 输出 | 实测 |
|---|---|---|
| 视觉输入 | 宣传片 85 s 铰链帧 → `[256,1536]` FP32 | 3.1 MB/帧 |
| 视觉塔 | `vision_256.rknn` → `[64,2048]` visual tokens | **620 ms**（VTIME） |
| 视觉问答 | `model.rkllm` 1.3.1 W8A8 → 真实回答文本 | prefill 1386 ms / 94 tok，gen 8536 ms / 66 tok |
| 文本编码 | 回答文本 → 24 个 Thinker token ids | `src/e94_tokens.py` |
| 自研 Thinker | `e5-decode-m1` 96 个 W8A8 M=1 子图 → 第 [0,16,23] 层隐藏态 | **366 ms/token**，导出 6144 维 `e94_feat6144.bin` |
| Talker + Codec | prefix KV 缓存 + 三核帧级并行（`CORE_0` Talker ∥ `CORE_1/2` Codec） | 16 帧 1791.5 ms（RTF 1.400），首帧音频 353.4 ms |
| 原生 PCM | `edgein_codec_f1_fp16.rknn` → 24 kHz float32 | **30720 samples / 1.28 s，0 NaN，peak 0.4656，rms 0.07668** |

代码改动：`src/e5_autoregressive.c` 新增 `E9_TOKENS_FILE`（从文件读 int32 token 序列）、`E9_FEAT_OUT`（拼第 0/16/23 层输出 6144 维 feat）与 `E9_NO_LMHEAD`（跳过 LM Head 打分）；`src/e84_talker_fused.c` 增加 `rk_get` 失败诊断打印。

## 过程中发现并解决的问题

1. **打包漏文件**：融合版 Talker 仍需调用原始 `T_backbone_layers_*_self_attn_o_proj` / `mlp_down_proj` 等 FP16 子图，补齐 `e84_talker/*.rknn` 后 177 个子图齐全。
2. **误用 M=64 子图**：`e4b-runtime/` 的 `L00_qkv_w8a8.rknn` 输入为 `[64,2048]`（131072 字节），而 `e5_autoregressive.c` 按 M=1 读 2048 字节导致越界崩溃；改用 `e5-decode-m1/` 的 M=1 子图后正常。
3. **DRM 路径下 auto-hybrid Codec 数值发散**：1 帧 hybrid Codec 输出 372～1844 个 NaN/INF 与 FP16 饱和尖峰（历史 golden feat 同样复现），与输入 feat 无关；换用纯 FP16 `edgein_codec_f1_fp16.rknn` 后 0 NaN、波形正常。这与 E8.7 在字符设备路径下 hybrid 可用的结论不同，属 DRM 路径特有的量化数值问题。

## 成片与声音口径

`out/edgein_real_npu_iphone_duo_voiced.mp4`（31 s，1280×720，AAC，11.1 MB）：按实测时间轴 1:1 回放宣传片 3 s / 85 s 帧、视觉塔 VTIME、RKLLM PERF 与逐字真实回答；音轨包含两段：

- 真实回答文本的中文朗读（Windows SAPI，便于听清回答内容）；
- **板端 Talker→Codec 原生 PCM**（1.28 s，由回答文本的 E6 隐藏态驱动，在 t=4.8 s 与 t=21.8 s 混入）。

代价：当前采用 FP16 融合 Talker（非 mix3 混合 W8A8），RTF 1.400；且 RKNPU 0.9.8 静默数值错误仍存在，长链路需进程级看门狗。后续可将 mix3 与纯 FP16 Codec 组合恢复到 RTF < 1。
