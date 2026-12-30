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

## 借出期间变更取证（2026-12-30）

| 检查项 | 结果 | 判断 |
|---|---|---|
| `/proc/version` | `6.6.101 (ycg@server) #1 SMP Tue Nov 24 07:20:24 UTC 2026` | 与借出前一致，内核镜像未换 |
| `/etc/init.cfg` | `2026-11-24 09:47:43` | 未改动 |
| `/system/etc/ueventd.config` | `2026-12-10 20:12:23` | 未改动 |
| `/vendor/etc/init.rknpu.sh` | `2026-12-10 20:16:15`（内容仍为 `ln -sfn /dev/dri/renderD129 /dev/rknpu` + `chmod 666` + `setenforce 0`） | 未改动 |
| `/sys/kernel/debug/rknpu/version` | `RKNPU driver: v0.9.8` | 与借出前一致 |
| `/proc/device-tree/compatible` | `rockchip,rk3588-toybrick-x10-linux`、`rockchip,rk3588` | 未改动 |
| `/vendor /system /etc` 近 10 天 mtime | 全为镜像构建时间戳（WiFi/蓝牙/系统 app/profile），无 12-28 之后的新写入 | 系统分区无刷机痕迹 |
| `/data/local/tmp` | 完全清空，仅剩 `debugserver` | **确定变化** |
| 启动时间 | 10:20:56 重建 `/dev/dri/*`、`/dev/dma_heap/*`、`/dev/rknpu` | **板子重启** |

补充排除：`librknnrt.so` 1.5.2（OHOS 版 `efe7de…`）、2.3.0、2.3.2、2.5.0 四版全部 ENOTTY；`/dev/rknpu` 分别指向 `renderD129`、`card1`、`renderD128` 时 ioctl `0xc0087200` 均返回 `ENOTTY`。`/sys/class/drm/renderD129/device/power/runtime_status` 为 `suspended`，NPU 电源域从未激活。

即：系统镜像层面的时间戳和版本与借出前一致，唯一确定的文件变化是 `/data/local/tmp` 清空 + 重启；但内核 DRM ioctl 行为与借出前不同，说明存在尚未捕获的底层变化（启动时的驱动 probe 状态、供电/外设或借用人做过的其他操作），需结合借出期间的实际操作确认。

## 诊断工具

- `src/e91_rknn_diag.c`：`rknn_init` 最小探针，`DIAG_BUFFER=1` 可切 buffer 模式。
- `src/e91_trace.c`：`LD_PRELOAD` open/ioctl 追踪器，交叉编译为 `e91_trace.so`。
