#!/bin/sh
# DAYU210 RKNPU DRM-path fix (E9.1).
#
# The board kernel is built with CONFIG_ROCKCHIP_RKNPU_DRM_GEM (no
# CONFIG_ROCKCHIP_RKNPU_DMA_HEAP), so the RKNPU driver registers only the DRM
# device /dev/dri/renderD129 and does NOT create a /dev/rknpu char device.
# /vendor/etc/init.rknpu.sh creates a symlink /dev/rknpu -> /dev/dri/renderD129,
# which makes librknnrt.so choose the char-device ioctl IOCTL_RKNPU_ACTION
# (0xc0087200, magic 'r') and fail with ENOTTY -> target 0xffffffff.
#
# Removing the symlink makes librknnrt.so fall back to the DRM path
# (/dev/dri/card1 + DRM_IOCTL_RKNPU_ACTION), which works with driver 0.9.8.
# Run once after boot (or add to the service startup script):
#   sh /data/local/tmp/rkllm-npu/e91_fix_rknpu.sh
if [ -L /dev/rknpu ]; then
  rm -f /dev/rknpu
  echo "E91 removed /dev/rknpu symlink -> librknnrt uses DRM path"
else
  echo "E91 /dev/rknpu symlink absent, DRM path already active"
fi
chmod 666 /dev/dri/card1 /dev/dri/renderD129 /dev/dma_heap/system 2>/dev/null
