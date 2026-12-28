# E8.7：Codec auto-hybrid 混合量化

日期：2026-12-28
环境：chunge（rknn-toolkit2 2.3.2）、DAYU210（RKNPU 0.9.8 / `CORE_0`）

## 结论

RKNN `quantized_hybrid_level=1/2` + `auto_hybrid_cos_thresh=0.995` 自动把敏感层回退 FP16，得到 200.1 MB 混合模型（FP16 235.3 MB，全 W8A8 120.2 MB）：板端 8 帧耗时 **542.21 ms**（FP16 621.43 ms，-12.7%；全 W8A8 469.59 ms），模拟器波形 cosine **0.98685**（FP16 0.999977；全 W8A8 0.895455）。

`level=1` 与 `level=2` 产物完全一致（大小与 cos 逐位相同），说明该模型上 hybrid 搜索已达到同一工作点。

## 方法与验收

`src/e87_codec_hybrid.py` 复用 `e83_calib/dataset.txt`（32 个真实 codes 窗口），对 `edgein_codec_clean.onnx` 开启 auto hybrid；build 约 495 s。

| 方案 | 大小 (MB) | 8 帧耗时 (ms) | 波形 cosine |
|---|---:|---:|---:|
| FP16 | 235.3 | 621.43 | 0.999977（板端 0.999945） |
| 全 W8A8 | 120.2 | 469.59 | 0.895455 |
| **auto-hybrid L1/L2** | **200.1** | **542.21** | **0.98685** |

板端探针 `e83_codec_probe` 输入输出仍为 INT32/FP16，无需修改解码逻辑。

## 端到端现状

```text
Talker mix3 后续帧边际 453.5 ms（单轮含首帧约 688 ms）+ Codec auto-hybrid 542.2 ms
  → 连续生成边际 995.7 ms / RTF 1.556；单轮约 1230 ms / RTF 1.922（保真 Codec FP16 边际 1.680）
```

Talker 稳态已实时（RTF 0.708），端到端剩余延迟全部在 Codec。auto-hybrid 的收益（12.7%）明显低于纯 W8A8（24.4%），且波形 cos 0.987 已有可闻噪声风险；若追求 PCM 保真，仍建议默认保留 Codec FP16。要端到端 RTF < 1，Codec 需压到 186 ms 以内，需要 INT4 量化或修复 RKNPU 多核后重排并行。
