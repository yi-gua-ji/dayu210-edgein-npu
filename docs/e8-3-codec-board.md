# E8.3：RVQ Codec 独立导出与板端移植

日期：2026-12-28
环境：chunge（torch 2.14.1 / onnx 1.16.2 / rknn-toolkit2 2.3.2）、DAYU210（RKNPU 0.9.8 / librknnrt 2.3.2）

## 结论

`EdgeInstantCodecDecoder` 已独立导出为 RK3588 FP16 RKNN（235.3 MB），板端真实 NPU 解码 8 帧 codes 输出 24 kHz PCM，**与 PyTorch 参考 cos=0.99994540、rms_diff=0.000847、peak/RMS 一致**；单次 8 帧耗时 621.43 ms（0.64 s 音频，RTF≈0.97）。

## 导出链路与三处关键坑

```text
model-duplex.safetensors (codec.* 271 权重 + 62 int8_scale)
  → 逐输出通道反量化为 FP32
  → FlatRVQ 等价改写（2 个 Gather 替代 16 路 Split）
  → ONNX opset17（456.6 MB）
  → 删除 8 个 IsNaN + 8 个 Where NaN 保护（RKNN 2.3.2 无 CPU IsNaN）
  → RKNN FP16（235.3 MB）
```

| 坑 | 现象 | 解法 |
|---|---|---|
| `int8_scale` 键前缀 | 未去 `codec.` 前缀导致 62 个 INT8 权重跳过反量化，输出饱和 ±1 | 先剥离 `codec.` 再按 `w.float() * scale[:, None]` 反量化 |
| RVQ 16 路 Split | RKNN `fold_constant` 报 `Cannot split ... Sum of sizes was 226` | 16 个 codebook 合并为 `cb0[2048,256]` + `cbr[15*2048,256]` 两个扁平表，用 2 次 Gather + ReduceSum 替代；与原始 RVQ `cos=0.99999994, maxdiff=0.000000` |
| `IsNaN` CPU 算子 | 板端 `Unsupport CPU op: IsNaN` 并 SIGSEGV | ONNX 图 surgery 删除 `IsNaN → Where(0, softmax)` 保护，下游直连 softmax；ORT `cos=1.00000012` 不变 |

## 精度逐级验收（8 帧 / 15360 samples）

| 阶段 | cosine | maxdiff | rms_diff |
|---|---:|---:|---:|
| FlatRVQ vs 原始 RVQ | 0.99999994 | 0.000000 | — |
| ONNXRuntime vs PyTorch | 1.00000012 | 0.000012 | 0.000001 |
| 去 IsNaN 后 ORT vs PyTorch | 1.00000012 | 0.000012 | 0.000001 |
| RKNN 模拟器 vs PyTorch | 0.99997711 | 0.011622 | 0.000546 |
| **板端 NPU vs PyTorch** | **0.99994540** | 0.018946 | 0.000847 |

板端探针 `E83-PROBE`：输入 `int32 [1,8,16]`（stride=512），输出 `float16 [15360]`（stride=30720），中位耗时 **621.43 ms**，峰值 0.3457 / RMS 0.0811（PyTorch 0.34496 / 0.08107）。

## 代码与产物

- `src/e83_codec_export.py` — 反量化加载、FlatRVQ 改写、ONNX 导出与 IsNaN 清理；
- `src/e83_codec_rknn.py` — RKNN FP16 转换与模拟器对照；
- `src/e83_codec_probe.c` — 板端 C 探针；
- 产物：`out/edgein_codec_clean.onnx`、`out/edgein_codec_fp16.rknn`、`out/e83_codes_i32.bin`。

## W8A8 量化负面实验

用 32 个重叠 codes 窗口校准导出 `edgein_codec_w8a8.rknn`（120.2 MB，输出 INT8 `scale=0.003090, zp=1`），板端 `469.59 ms/8 帧`（较 FP16 提速 1.32×，RTF≈0.73），但 **cos 仅 0.895455**（`rms_diff=0.038`），明显劣于 FP16 的 0.999945。输入 `int32 codes` 的 `qnt_type` 保持 scale=1.0 未被破坏，误差来自 W8A8 对解码器 SnakeBeta/转置卷积等敏感算子的量化损失。默认仍采用 FP16；后续需混合量化（仅量化大 Conv/Linear）才可能兼顾速度与精度。

## 下一步

1. 混合量化 Codec（保留敏感算子 FP16）以压低 621 ms/8 帧耗时；
2. 接入流式 PCM 播放与分句缓冲；
3. E8.4/E8.5：Talker 板端移植并接 E6 Thinker 隐藏态。
