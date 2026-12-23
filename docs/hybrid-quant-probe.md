# P2：视觉混合量化探索结论（2026-12-23）

## 结论先行

**RKNN 2.3.2 的自动混合量化（`quantized_hybrid_level`）不适用于本视觉模型**，报
`ValueError: This model does not support expand batch, Therefore, the 'proposal' function cannot be used!!`。
全 INT8 仍为 cosine 0.242（不可用）。手工 QDQ 逐层混合成本较高且收益不确定，暂缓投入。

## 探索过程

1. 发现 `rknn.config` 支持 `quantized_hybrid_level` 与 `auto_hybrid_cos_thresh`（自动混合量化：敏感层保 FP16），无需手改 ONNX。
2. 为在 chunge 复现导出，修复了转换链的环境隔离问题：
   - torch 2.6 的 `torch.onnx.export` 需显式 `dynamo=False`，否则 `torch.export` 在 `transformers/vision_utils.py:178` 因 data-dependent shape 失败；
   - 用 `pip --target ~/edgein/export-pkgs` 装 `onnx==1.18.0 + onnxscript==0.7.2` 专供 ONNX 导出，系统 Python 保持 `onnx==1.16.2 + protobuf==4.25.4`（RKNN 2.3.2 要求），运行时严格隔离 `PYTHONPATH`；
   - `export_vision_onnx.py` 与 `gen_calib.py` 改为 `SRC`/`OUTDIR` 环境变量可控。
3. 256 档 ONNX 导出成功：`ONNX vs torch cosine=1.000000`，校准集 10 样本。
4. 混合量化结果（256 档，held-out 红图 vs FP16 ONNX）：

| 配置 | 结果 |
|---|---|
| `quantized_hybrid_level=1, thresh=0.99` | ❌ `hybrid_proposal` 要求 expand batch |
| `quantized_hybrid_level=2, thresh=0.99` | ❌ 同上 |
| `quantized_hybrid_level=3, thresh=0.99` | ❌ 同上 |
| `quantized_hybrid_level=0, thresh=0.99` | 等同全 INT8，cosine **0.242068**（与历史全 INT8 一致） |

## 原因分析

RKNN 自动混合量化的 proposal 阶段需要用 batch>1 的图做敏感度评估，而导出的视觉模型输入是
固定 `(N, 1536)` 的 patch embedding（N=64/144/256），无 batch 维，无法 expand batch。

## 后续可选路径（均未实施）

1. **导出时加 batch 维**：将 ONNX 输入改为 `(B, N, 1536)`、输出 `(B, NTOK, 2048)`，使 RKNN 能 expand batch 再做自动混合量化；需验证 `rknn.config` 是否接受 3D 输入且板端服务端同步改 memcpy 布局。
2. **手工 QDQ 混合**：在 ONNX 中仅对 QKV/MLP 的 MatMul 插入 `QuantizeLinear/DequantizeLinear`，其余层保 FP16；需逐层验证精度，转换迭代成本高。
3. **暂缓 P2**：P1 交互体验三件套（流式朗读 + 屏幕流/PREFILL + VAD）已将端到端从 ~10 s 降到 3.2 s，视觉编码 3.1 s 在用户开口前已完成，混合量化的边际收益显著下降。

## 复现

chunge 上 `~/edgein/run_p2.sh`、`~/edgein/src/quant_vision_hybrid.py`（环境变量 `VSIZE` / `HYBRID_LEVEL` / `HYBRID_THRESH`）。
