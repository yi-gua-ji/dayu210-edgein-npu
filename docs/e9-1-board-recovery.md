# E9.1 DAYU210 归还后板端环境恢复与 NPU ioctl 诊断

日期：2026-12-30。目标：从真实板端演示出发重建环境，第一步恢复板端资产并验证视觉塔。

## 已完成

板端 `/data/local/tmp` 在借出期间被清空。已从本地 `D:\BME\EdgeIN\PC\rkllm-pkg\board` 重建：

- `lib/`（13 个文件：显式 glibc loader + 12 个 so，含 `librknnrt.so` 2.3.2、`librkllmrt.so`）
- `vision_llm_server`、`pixels_red_256.bin`
- `vision_256.rknn`（650 MB，md5 `076bf1e908fdfb6a3b4cd0a64d28c2c7` 与本地一致）
- 诊断用 `vision_256_hybrid.rknn`（337 MB）、`mini.rknn`（`rk_repeat_L00_mlp_up_w8a8.rknn`，25 MB）

## 阻塞点：`rknn_init` 的 ioctl 返回 ENOTTY

所有 RKNN 模型（650 MB FP16 视觉塔、337 MB hybrid 视觉塔、25 MB 最小模型）在 `rknn_init` 阶段均失败：

```text
E RKNN: Meet unsupported target type: 0xffffffff
E RKNN: Meet unsupported rknn target type: 0xffffffff
Signal 11   # 探针未检查 rknn_init 返回值，随后 rknn_set_core_mask(0) 崩溃
```

排除项：

1. 模型文件完整性：md5 与本地一致；buffer 模式（整文件读入内存传 `rknn_init`）同样失败。
2. 用户态版本：2.3.0 / 2.3.2 / 2.5.0 三版 `librknnrt.so` 全部失败。
3. 设备节点权限与指向：`/vendor/etc/init.rknpu.sh` 设计上执行 `ln -sfn /dev/dri/renderD129 /dev/rknpu` 并 `chmod 666`；`/dev/rknpu`、`/dev/dri/renderD129`、`/dev/dri/card1` 均可 `open()` 成功；SELinux `enforce=0`。
4. 内核版本与设备树：`6.6.101`（`ycg@server` 编译，Nov 24），`/sys/kernel/debug/rknpu/version` = `RKNPU driver: v0.9.8`，`/proc/device-tree/compatible` 含 `rockchip,rk3588`，`/sys/dev/char/226:129/device/uevent` = `DRIVER=RKNPU` / `OF_COMPATIBLE_0=rockchip,rk3588-rknpu`。重启板子后仍失败。

用 `src/e91_trace.c`（`LD_PRELOAD` 拦截 `open/openat/ioctl`）得到决定性证据：

```text
=== PATH MODE ===
[T] open /dev/rknpu -> 3 errno=0
[T] ioctl fd=3 req=0xc0087200 -> -1 errno=25   # ENOTTY，重复 5 次
E RKNN: Meet unsupported target type: 0xffffffff
```

`0xc0087200` 是 `_IOWR('r', 0, 8)`（RKNPU 私有 ioctl）。驱动对该 ioctl 返回 `ENOTTY`，NPU 全程未上电（`/sys/kernel/debug/rknpu/power` 保持 `off`），runtime 因此拿不到硬件 target 类型并返回 `0xffffffff`。`/dev/rknpu` 改指 `card1` 或 `renderD128` 同样失败。

## 结论与待确认

问题在**内核 NPU 驱动 / DRM ioctl 接口层**，不是模型、库版本或板端部署脚本。借出前同一套内核 0.9.8 + `librknnrt.so` 2.3.2 可正常跑视觉塔（761.10 ms/帧）与全部自研 Runtime；归还后同一 ioctl 不再被支持，说明借出期间内核/驱动或 vendor 镜像发生了变化（例如重编刷入的内核配置、RKNPU 驱动版本/编译选项不同）。

需要确认：借出期间是否刷机、重编或替换过内核/vendor 镜像？是否有当时可工作的内核或完整系统备份？若无法恢复原驱动，则需按当前驱动的 ioctl 接口匹配对应版本的 `librknnrt.so`（或重建内核 RKNPU 驱动）。

## 诊断工具

- `src/e91_rknn_diag.c`：`rknn_init` 最小探针，`DIAG_BUFFER=1` 可切 buffer 模式。
- `src/e91_trace.c`：`LD_PRELOAD` open/ioctl 追踪器，交叉编译为 `e91_trace.so`。
