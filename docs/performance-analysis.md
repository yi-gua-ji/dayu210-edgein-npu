# DAYU210 性能分析报告 — EdgeIn-Omni-2B NPU 部署

> 测量日期：2026-12-17 ~ 2026-12-18
> 硬件：DAYU210（RK3588S，3× RKNPU，LPDDR4X 8GB，OpenHarmony HiHopeOS 6.1.0.35，RKNPU driver 0.9.8）
> 运行时：librknnrt 2.3.2 + rkllm-runtime 1.3.1（均为当时最新版）
> 模型：vision_512.rknn（fp16，1024 patch → 256 token）、audio.rknn（fp16，10s → 130 token）、model.rkllm（Thinker W8A8，4096 ctx）
> 原始数据：`docs/vision512-perf.txt`（逐算子完整报告）、板端 server.log、GUI 实测记录

---

## 一、测量方法

| 手段 | 覆盖范围 | 说明 |
|---|---|---|
| `RKLLMResult.perf`（rkllm.h RKLLMPerfStat） | LLM prefill / 生成分离计时 + 内存 | FINISH 回调捕获，精确到毫秒与 token 数 |
| `RKNN_QUERY_PERF_DETAIL`（需 `RKNN_FLAG_COLLECT_PERF_MASK`） | 视觉/音频编码器**逐算子**耗时、目标设备（NPU/CPU/GPU）、MAC 利用率、RW 量 | 输出到 server.log（`NPPROF` 行） |
| 服务端 VTIME/VTIME2/ATIME 行 | 各阶段墙钟时间 | 经 USB/TCP 从 PC 客户端测量 |

注意事项：
- `ATIME` 包含 prefill + 生成，需用 PERF 分离；
- 性能查询需在 `rknn_init` 时带 flag；**首次编码后立即查询可能返回空**（视觉侧需用新图触发后取第二次）；
- NPU governor 原为 `rknpu_ondemand`，实验前已锁 `performance`（1GHz 满频）。

---

## 二、端到端耗时分解（512×512 图 + 10s 语音，联合推理）

| 阶段 | 实测耗时 | 占比 |
|---|---:|---:|
| Thinker Prefill（415 token） | **6445 ms** | **60.3%** |
| 视觉编码（1024 patch） | 3070 ms | 28.7% |
| 音频编码（1003 mel 帧） | 617 ms | 5.8% |
| 文字生成（5 token） | 563 ms | 5.3% |
| **合计** | **10.70 s** | |

结论：**LLM prefill 与视觉编码合计占 89%**，是仅有的两个值得投入的优化目标。音频编码和生成都是小头。

---

## 三、视觉编码器逐算子分析（512×512，24 层 ViT，hidden=1024，16 heads×64，MLP 4096）

### 3.1 执行设备分布

| 设备 | 耗时 | 占比 |
|---|---:|---:|
| NPU | 3018.52 ms | **99.04%** |
| CPU | 29.33 ms | 0.96% |
| GPU | 0 | — |

**CPU 回退仅占 0.96%**——此前"LayerNorm/Softmax 落 CPU 导致慢"的推测被数据否定。即使把 CPU 算子全部消除，也只能省 29ms。

### 3.2 算子耗时排行（合计 3047.85 ms）

| 算子 | 调用次数 | 耗时 | 占比 | 单层均值 |
|---|---:|---:|---:|---:|
| **exSDPAttention** | 24 | **1433 ms** | **47.0%** | 59.7 ms |
| **ConvAdd**（attn.proj + MLP fc2） | 48 | **606 ms** | **19.9%** | attn 2.05ms / fc2 23.2ms |
| Conv（QKV 投影） | 76 | 349 ms | 11.5% | 5.0 ms |
| ConvExGelu（MLP fc1） | 24 | 344 ms | 11.3% | 14.3 ms |
| exNorm | 49 | 119 ms | 3.9% | 2.4 ms |
| Mul（RoPE 旋转） | 96 | 69 ms | 2.3% | 0.7 ms |
| Split | 72 | 62 ms | 2.0% | 0.9 ms |
| InputOperator | 1 | 27 ms | 0.9% | — |
| Add（残差/位置） | 49 | 24 ms | 0.8% | — |
| 其他 | — | ~15 ms | 0.5% | — |

前四类算子占 **89.6%**。另有一次性 Patch Embedding 大卷积 168ms（第一层）。

### 3.3 关键结构发现

1. **exSDPAttention 每层 59.7ms，且各层几乎恒定**（59.6~59.8ms）——注意力对 1024 个 patch 做全局注意力，矩阵规模随序列长度平方增长：
   - 256 档（64 输出 token）：注意力矩阵 1×
   - 384 档：5.06×
   - 512 档（1024 patch）：**16×**
   - 768 档：81×
   这解释了 256→512 编码时间 538ms→3070ms 的主要增长。
2. **GQA 展开被物化**：模型原生 Q=16 头 / KV=4 头；导出时为兼容 ONNX 符号器将 KV `repeat_interleave` 到 16 头。逐算子报告中可见每层多了 2 个 `(16,64)×(64,64)` 的 Slice+Gather+Conv（各 ~0.5ms）——展开不仅浪费计算，还放大了 SDPA 的 KV 内存占用 4 倍。
3. **NPU MAC 利用率普遍偏低**：QKV 42%、attn.proj 34%、MLP fc1 19.5%、fc2 12%、Patch Embed 62%。fp16 大矩阵乘法远未吃满 NPU，这是 fp16 数据通路与算子切分方式共同导致。
4. 报告的累计 RW 约 2.2 GiB/次推理——激活值在 DDR 的搬运量可观（与 LPDDR4X 实际带宽叠加看待）。

### 3.4 定频对照实验（排除频率因素）

| 状态 | 512 编码耗时 |
|---|---:|
| NPU governor `rknpu_ondemand`（动态） | 3098 ms |
| NPU governor `performance`（锁 1GHz 满频） | 3052 ms |

结论：**频率/带宽余量不是瓶颈，瓶颈在算子执行效率本身**（fp16 吞吐 + 低 MAC 利用率 + GQA 展开浪费）。DDR 频控在 OHOS 上未暴露 sysfs，无法实验。

---

## 四、Thinker Prefill 分析

| 场景 | Token 数 | Prefill | 吞吐 |
|---|---:|---:|---:|
| 首次图音联合（256 视觉 + 130 音频 + 文本） | 415 | 6445 ms | 64.4 tok/s |
| 带图 ASK（256 视觉 + 文本） | 280 | 3990 ms | 70.0 tok/s |
| **视觉 KV 复用后的音频轮** | **157** | **3026 ms** | 50.6 tok/s |
| 纯文本短追问（复用全部 KV） | ~20 | — | 快路径 0.7s |

- 吞吐量级 50~70 tok/s，与输入长度基本无关 → **RKLLM kernel 的固定吞吐上限**，理论 NPU 算力（6 TOPS INT8）利用率约 4-5%。
- **KV 复用已验证有效**：画面不变时跳过 256 视觉 token，单次省 ~2.7s。
- ⚠️ **KV 复用的多轮语义正确性尚未充分验证**：实测中出现过回答偏离（详见"待验证"清单），需建立回归测试。

---

## 五、瓶颈结论（按优化价值排序）

1. **Thinker Prefill（60%）**：RKLLM kernel 固定吞吐 50-70 tok/s，理论利用率仅 ~5%。在不换引擎的前提下，唯一路径是**减少 prefill token 数**。
2. **视觉 Attention（编码内 47%）**：fp16 全局注意力 + GQA 展开。优化方向：混合精度量化（Attention/MLP matmul → INT8）、消除 GQA 展开、（激进）窗口注意力。
3. **视觉线性层与卷积（42%）**：MLP/投影的 INT8 化收益直接。
4. 音频编码（5.8%）：绝对值已小，但**窗口长度决定 prefill token 数**（10s=130 token → 2.1s prefill），缩短窗口收益比优化编码器更大。
5. CPU 回退（0.96%）：**不是瓶颈，不值得投入**。

### 理论收益上限（视觉编码 3.05s 基准）

| 措施 | 预计耗时 | 相对 |
|---|---:|---:|
| Attention 加速 2× | 2.33s | -23.5% |
| Attention + 三类 Conv 全部 2× | 1.68s | -44.8% |
| 四类算子全部 4× | 1.00s | -67.2% |

第一阶段现实目标：**512 编码 1.8~2.2s**（混合量化 INT8 matmul + fp16 敏感层）。

---

## 六、已排除的方向（避免重复投入）

| 假设 | 验证方式 | 结论 |
|---|---|---|
| CPU 算子回退是编码慢的根因 | 逐算子 perf 报告 | ❌ 仅 0.96% |
| NPU/CPU 频率不足 | 定频对照实验 | ❌ 无提升 |
| 全 INT8 量化可提速 | 板端数值校验（normal/kl） | ❌ cosine 0.24–0.38，精度崩坏 |
| RKLLM runtime 有更新版 | release 调研（1.3.1 为 2026-09-29 最新） | ❌ 无升级空间 |
| 多设备/工具链问题 | 多轮实机排查 | 已修复（hdc -t、BOM、tmux 等，见 README） |

---

## 七、后续优化路线图

| 优先级 | 任务 | 预期收益 | 状态 |
|---|---|---|---|
| P0 | 短音频窗口模型（4s/2s，token 130→52/26） | 音频 prefill 2.1s→0.4-0.8s | 待做 |
| P0 | KV 复用多轮语义正确性回归测试 | 消除上下文漂移风险 | 待做 |
| P0 | GQA 展开分析（保留原生 GQA 导出） | 可能减少 KV 搬运 4× | 待做 |
| P1 | 512 视觉混合量化（INT8 matmul + FP16 敏感层） | 编码 3.1s→1.8-2.2s | 待做 |
| P1 | 视觉提前编码 + Prefill（异步流水线） | 感知延迟显著下降 | 待做 |
| P1 | 流式分句朗读 | 感知延迟减半 | 待做 |
| P2 | 视觉 Token 压缩 / Token Merging | prefill 线性下降 | 需精度验证 |
| P3 | 自研/MNN 引擎（中间层访问 + prefill kernel） | 全双工与 Talker 的前置条件 | 数周级，风险：Qwen3.5 混合注意力支持 |

---

## 八、附录

- 逐算子完整数据：`docs/vision512-perf.txt`
- 代码：`src/vision_llm_server.cpp`（PERF/NPPROF 采集实现）、`src/convert_vision_rknn.py`（VSIZE 参数化转换）
- 复现：`python test_bench.py`（LOAD → ASK → 同画面 JOINT），server.log 中 grep NPPROF
