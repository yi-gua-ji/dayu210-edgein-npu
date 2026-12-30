"""E9.2: extract real iPhone Duo promo frames -> [256,1536] FP32 patch embeddings
for the DAYU210 vision tower (vision_256.rknn).
Run on chunge: python3 src/e92_promo_embeddings.py
"""
import os, sys
import cv2
import numpy as np
from PIL import Image

ROOT = "/home/ycg/edgein"
sys.path.insert(0, ROOT)
from edgeinstant.hf.processing_edgeinstant import EdgeInstantProcessor  # noqa: E402

PROMO = ROOT + "/assets/iphone_duo_promo.mp4"
OUT = ROOT + "/out"
TIMES = [3, 8, 14, 85, 100]

proc = EdgeInstantProcessor.from_pretrained(ROOT + "/bf16", local_files_only=True)
cap = cv2.VideoCapture(PROMO)
assert cap.isOpened(), PROMO
for t in TIMES:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, bgr = cap.read()
    if not ok:
        print("E92 FRAME FAIL", t, flush=True)
        continue
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA))
    pv = proc(images=img, return_tensors="pt")["pixel_values"]
    pv = pv.float()
    arr = pv.reshape(-1).numpy().astype(np.float32)
    assert arr.size == 256 * 1536, (t, arr.size)
    p = f"{OUT}/e92_promo_{t}s.bin"
    arr.tofile(p)
    cv2.imwrite(f"{OUT}/e92_promo_{t}s.jpg", cv2.resize(bgr, (640, 360)))
    print(f"E92 FRAME t={t}s shape={tuple(pv.shape)} norm={np.linalg.norm(arr):.3f} -> {p}", flush=True)
cap.release()
