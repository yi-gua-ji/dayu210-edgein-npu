#!/bin/bash
set -e
source /opt/edgein-int8/env.sh
W=/mnt/c/Users/18356/Documents/Codex/2026-12-16/new-chat-2/work
echo "==== ONNX export 512 ===="
VSIZE=512 python3 $W/export_vision_onnx.py 2>&1 | grep -E "exported|cosine|DONE" || true
echo "==== RKNN convert 512 ===="
VSIZE=512 /opt/rknn232-venv/bin/python3 $W/convert_vision_rknn.py 2>&1 | grep -vE "OpFusing|it/s\]|UserWarning|Loading :" | tail -8
echo ALL-DONE
