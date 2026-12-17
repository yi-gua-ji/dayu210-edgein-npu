"""Preprocess an image into a pixel bin for the DAYU210 vision RKNN.
Usage (WSL): python3 prep_image.py <image_win_path> <out_bin_win_path> [size]
"""
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/opt/edgein-int8/source")
from edgeinstant.hf.processing_edgeinstant import EdgeInstantProcessor

S = int(sys.argv[3]) if len(sys.argv) > 3 else 256
src = sys.argv[1].replace("/mnt/", "", 1) if False else sys.argv[1]
dst = sys.argv[2]

p = EdgeInstantProcessor.from_pretrained("/opt/models/edgein-bf16", local_files_only=True)
img = Image.open(src).convert("RGB")
inputs = p(images=img, return_tensors="pt")
pv = inputs["pixel_values"].to(torch.float32).numpy()
grid = inputs["image_grid_thw"]
n_tok = int(grid[0].prod()) // 16
pv.tofile(dst)
print(f"OK {pv.shape} grid={grid.tolist()} tokens={n_tok} -> {dst} ({os.path.getsize(dst)} bytes)")
