# E11.0/E11.1：内存审计、精确分段计时与分阶段加载

日期：2026-12-30。目标：核实「4 GB NPU 内存池」假设，测量每类 RKNN 上下文的真实占用，验证分阶段加载能否把 80 token 视觉问答首声从 32.89 s 压下来。

## 一、内存审计结论（`src/e110_mem_audit.c`，`RKNN_QUERY_MEM_SIZE` + `/proc/meminfo`）

板端总内存 7.84 GB，空闲时 `MemAvailable≈6.9 GB`；`embed_fp16.bin` 970 MB 为文件 `mmap`，不计入 NPU 专用内存。

| 模型组 | 上下文数 | weight | internal | 进程 RSS 增量 |
|---|---:|---:|---:|---:|
| `vision_256.rknn` | 1 | 661.2 MB | 9.4 MB | **667 MB** |
| `e4b-runtime/`（M=64） | 96 | 1377.5 MB | 109.8 MB | **1492 MB** |
| `e5-decode-m1/`（M=1 + 32 LM Head） | 128 | 1888.1 MB | 2.7 MB | **1829 MB** |
| `e84_talker_fused_all/` | 177 | 978.2 MB | 3.1 MB | **958 MB** |
| `edgein_codec_f1_fp16.rknn` | 1 | 228.1 MB | 1.5 MB | ~230 MB |

**真正的上限不是 4 GB 整板内存，而是约 3.5 GB 进程 RSS / 3.3 GB 可用内存**（推测为 RKNPU DRM/DMA 缓冲分配上限）：

- 独立 `hold` 305 个上下文（M64+M1+Talker 混合）成功，`avail=4116 MB`、`rss=2783 MB`；
- `staged` 模拟 A→B→C 全部成功，`B_M64_FREED` 后 `avail` 回到 6867 MB（释放彻底）；
- 但常驻 M1+Talker+Codec+vision（307 上下文，`rss=3343 MB`）后再按需加载第 15 个 M64 子图即报 `failed to malloc npu memory`。

**驱动坑**：在 DRM 路径下对 `vision_256.rknn` 调用 `rknn_destroy()`（含/不含 `rknn_destroy_mem`、加 `rknn_mem_sync` 与 `usleep(100000)` 均试过）会在释放后触发 `Signal 11`。因此分阶段加载采用**独立进程**，进程退出自然释放全部上下文，避免运行时销毁。

## 二、精确分段计时（`src/e10_resident.c` / `src/e110_vision_enc.c` / `src/e110_prefill.c`）

修正了原 `PREFILL` 行在 M=1 尾段之前发出的计时错误；现在 `PREFILL` 在完整预填充之后才输出，并新增 `SPLIT` 明细与 `E11 MEM` 内存快照。

80 token 视觉问答（81 token 提示：4 prefix + 64 visual + 13 suffix，预填充 80 token）实测：

| 阶段 | 耗时 |
|---|---:|
| A：视觉编码进程（加载 768 ms + `rknn_run` 771 ms） | **1545 ms** |
| B：M=64 预填充进程（加载 1703 ms + 80 token 补零成 128 行 2847 ms） | **4673 ms** |
| B'：只跑整块 64 token（加载 1703 ms + 1531 ms） | **3283 ms** |
| C：常驻进程启动（M1 128 + Talker 177 + Codec + vision） | **18259 ms** |
| C：16 token M=1 尾段 + 首次 token 生成 | **7.36 s**（首声，含 16×0.43 s + 0.48 s） |

**首轮总延迟** A+B'+C≈23.1 s + 7.36 s ≈ **30.5 s**，与原先 32.89 s 相近（C 进程启动 18.3 s 占主导，但常驻后只付一次）。**第二轮起**（C 已常驻）为 A 1.55 + B' 3.28 + 7.36 ≈ **12.2 s**，比 32.89 s 降 2.7×。

## 三、数值正确性与阻塞点

1. **补零污染**：M=64 只处理整块，80 token 的尾 16 token 若补零到 64 行，`gdn_kernel` 的共享状态会被 48 行零输入污染，Stage C 输出退化为 `izar` 重复。
2. **M64→M1 状态交接漂移**：改为整块 64 token + 16 token M=1 尾段后，输出 `w norm` 仍不连贯。E7.1 曾测得 M=256→M=1 状态 cosine `0.879～0.999`，说明两套实现的 GDN/conv 状态存在固有数值漂移，长尾精度不足以稳定保持 argmax。
3. **结论**：E11.1 分阶段加载**解决了内存与加载可行性**，但单独无法把首声压到 <5 s；必须同时做 E11.2（M=16/M8 短批量以消除 16 token M=1 尾段与补零）并统一 M64/M1 状态递推数值，否则批量预填充的收益会被交接漂移抵消。

## 四、新增工具

- `src/e110_mem_audit.c`：`stat` / `hold` / `staged` 三种内存审计模式
- `src/e110_vision_enc.c`：独立进程视觉编码 → `img_vec.bin`
- `src/e110_prefill.c`：独立进程 M=64 预填充 + 状态落盘，支持 `E11_NPREFILL`
- `src/e10_resident.c`：新增 `SPLIT` 精确计时、`E11_MEM` 快照、`E11_STATE_FILE` / `E11_SKIP_PREFILL` / `E11_TAIL_FROM`
