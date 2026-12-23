"""Generate INT8 calibration dataset (npy samples) for the vision encoder."""
import os
import numpy as np
import torch
from PIL import Image

S = int(os.environ.get("VSIZE", "384"))
OUT = os.path.join(os.environ.get("OUTDIR", "/home/ycg/edgein/out/vision-onnx"), f"calib{S}")
os.makedirs(OUT, exist_ok=True)

import sys
sys.path.insert(0, "/opt/edgein-int8/source")
from edgeinstant.hf.processing_edgeinstant import EdgeInstantProcessor

proc = EdgeInstantProcessor.from_pretrained(
    os.environ.get("SRC", "/home/ycg/edgein/bf16"), local_files_only=True)

colors = [
    (220, 30, 30), (30, 200, 40), (30, 60, 220), (240, 240, 240),
    (20, 20, 20), (128, 128, 128), (255, 200, 0), (180, 60, 200),
]
paths = []
for i, c in enumerate(colors):
    img = Image.new("RGB", (S, S), c)
    inputs = proc(images=img, return_tensors="pt")
    pv = inputs["pixel_values"].to(torch.float32).numpy()
    p = f"{OUT}/calib_{i}.npy"
    np.save(p, pv)
    paths.append(p)

arr = np.zeros((S, S, 3), dtype=np.uint8)
gx = np.linspace(0, 255, S, dtype=np.uint8)
arr[:, :, 0] = gx[:, None]
arr[:, :, 1] = gx[None, :]
arr[:, :, 2] = 128
rng = np.random.default_rng(3)
noise = rng.integers(0, 256, (S, S, 3), dtype=np.uint8)
for j, im in enumerate([Image.fromarray(arr), Image.fromarray(noise)]):
    inputs = proc(images=im, return_tensors="pt")
    pv = inputs["pixel_values"].to(torch.float32).numpy()
    p = f"{OUT}/calib_{10+j}.npy"
    np.save(p, pv)
    paths.append(p)

with open(f"{OUT}/dataset.txt", "w") as f:
    f.write("\n".join(paths))
print(f"calibration: {len(paths)} samples written to {OUT}/dataset.txt")
