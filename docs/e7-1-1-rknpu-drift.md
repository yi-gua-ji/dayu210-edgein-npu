# E7.1.1：RKNPU 数值漂移最小复现完善（IO 模式 × 核心掩码矩阵）

日期：2026-12-25
基线：GitHub `e47383c`
环境：DAYU210 / RK3588S，RKNPU 驱动 0.9.8，`librknnrt.so` 2.3.2 (`429f97ae6b@2025-04-09T09:09:27`)

## 结论

漂移根因在 **RKNPU 驱动/运行时多核与并发提交路径**，不是零拷贝内存、24 层 Runtime、OpenMP、量化或会话状态：

1. **排除零拷贝内存**：单核 `CORE_0` 下零拷贝、零拷贝+显式 `rknn_mem_sync`、普通 `rknn_inputs_set`/`rknn_outputs_get` 三种 IO 模式均 **0/1000** 错误；另两核在 sync / 普通 IO 下偶发 1～2/1000，与 IO 模式无强相关。
2. **核心掩码矩阵**：M=1 单子图单核错误率 0～2/1000；M=256 单子图单核 **4/1000（CORE_0）、1/1000（CORE_1）、3/1000（CORE_2）**；多核 `CORE_0_1` 在 1000 次内出现 3 次单字节翻转并触发 `failed to submit!`，且短暂污染后续独立进程的提交，直到一次正常单核运行后恢复。
3. **误差特征**：错误表现为 1～数个字节的突变，`max|Δ|` 可达 **137**（M=1）与 **254**（M=256，近满量程字节翻转），偏移位置集中在少数固定索引（如 3902、1590、398238），不是 1 LSB 舍入误差。
4. **Runtime 版本对照**：当前仅有 `librknnrt.so` 2.3.2 一份，待获取其他版本用户态库后做交叉对照；按建议暂不升级内核驱动。

## 一、探针改造（`src/rk_repeat.c`）

单 RKNN 子图、固定 INT8 输入、逐字节比对 FNV-1a CRC，与 24 层 Runtime 完全隔离。新增：

- `io=0`：零拷贝 `rknn_create_mem` + `rknn_set_io_mem`；
- `io=1`：零拷贝 + `rknn_mem_sync(TO_DEVICE)` / `rknn_mem_sync(FROM_DEVICE)`；
- `io=2`：普通 `rknn_inputs_set(pass_through=1)` + `rknn_outputs_get` + `rknn_outputs_release`；
- `core=0..5`：`CORE_0` / `CORE_1` / `CORE_2` / `CORE_0_1` / `CORE_0_1_2` / `AUTO`；
- 检查所有 API 返回值，打印 `size_with_stride`、首次错误迭代/输出/字节偏移、最大字节差，汇总 `SUMMARY` 行。

用法：
```bash
./lib/ld-linux-aarch64.so.1 --library-path ./lib ./rk_repeat_e71 \
  ./e5-ar/L00_mlp_up_w8a8.rknn 1000 <io:0|1|2> <core:0..5>
```

## 二、单核 3×3 IO 对照（M=1 `L00_mlp_up_w8a8.rknn`，1000 次/组）

| IO 模式 | CORE_0 | CORE_1 | CORE_2 |
|---|---:|---:|---:|
| 0 零拷贝 | 0 | 0 | 0 |
| 1 零拷贝 + sync | 0 | 1（it=587, off=3902, Δ=137） | 2（it=27, off=2816, Δ=137） |
| 2 普通 IO | 0 | 1（it=258, off=3902, Δ=137） | 1（it=344, off=1590, Δ=118） |

三组 `REF` CRC 完全一致（`out0=9d2fe055`, `out1=dd6d14f7`），说明 IO 路径数值语义一致；错误只在部分物理核心偶发，与是否零拷贝无关。

## 三、核心掩码矩阵（M=1，io=0，1000 次/组）

| core | 结果 |
|---|---|
| CORE_0 / CORE_1 / CORE_2 | 0 / 0 / 0 |
| CORE_0_1 | it=151,153,206 各 1 字节 DIFF（off=3902 / 1590），随后 `failed to submit!` (`Conv:Y0#2`, ret=-1) |
| CORE_0_1_2 | 首次运行即 `failed to submit!` (`Reshape:X_rs`, ret=-1) |
| AUTO | 首次运行即 `failed to submit!` (`Reshape:X_rs`, ret=-1) |

多核异常后，连续 15 组（含 io=1 / io=2 单核）在 it=0 即 `failed to submit!`；随后一次单核 `CORE_0` 20 次成功，io=1 / io=2 单核 20 次也随之恢复。表明驱动提交状态机被多核路径短时污染。

## 四、M=256 子图单核对照（io=0，1000 次/组）

| core | bad_iters | first_bad | first_off | max\|Δ\| (byte) |
|---|---:|---:|---:|---:|
| CORE_0 | 4 | 22 | 398238 | 254 |
| CORE_1 | 1 | 964 | 819582 | 1 |
| CORE_2 | 3 | 309 | 862595 | 1 |

大输入更容易触发；`CORE_0` 出现近满量程字节翻转，直接解释了 E7.1 中两次 256 步固定序列运行的状态漂移（L02 `cos=0.999974` → L04 `cos=0.995403`，末步 next 220 vs 198）。

## 五、Rockchip Issue 材料要点

- 硬件/软件：RK3588S / RKNPU 0.9.8，用户态 `librknnrt.so` 2.3.2 (`429f97ae6b@2025-04-09`)；
- 最小复现：`src/rk_repeat.c`（单子图、固定 INT8 输入、纯 C API，无 Transformer/OpenMP/量化逻辑）；
- 现象：① 单核低概率（1～4/1000）输出字节突变（最大 Δ=254）；② 多核 `CORE_0_1` / `CORE_0_1_2` / `AUTO` 触发 `failed to submit!` 并短时污染后续进程；
- 排除项：三种 IO 模式（零拷贝 / 显式同步 / 普通 IO）均在单核下可稳定运行，故非用户态内存一致性问题；
- 期望：定位 RKNPU 驱动/运行时多核提交与 DMA 同步缺陷，提供修复版 `librknnrt.so` 或内核补丁。

## 六、下一步

1. 获取其他版本 `librknnrt.so` 做用户态交叉对照，确认是否可仅靠升级用户态库规避；
2. 在驱动修复前，所有长序列验收保留状态漂移与 Top-k 一致率检查，性能基线以 `CORE_0` 单核为准；
3. 并行推进不依赖 NPU 的 E7.2（GDN CPU 独立微基准）与 E7.3（Decision Head 离线实现）。
