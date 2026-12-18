from PIL import Image, ImageOps
import numpy as np

def prepare(image, size=512):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    frame = ImageOps.pad(rgb, (size, size), method=Image.Resampling.BICUBIC, color=(127,127,127))
    a = np.asarray(frame, dtype=np.float32) / 127.5 - 1
    # Grid of 2x2 merge groups, patches, channels, duplicated temporal frames.
    g = size // 32
    p = a.reshape(g,2,16,g,2,16,3).transpose(0,3,1,4,6,2,5)
    return frame, np.repeat(p[...,None,:,:],2,axis=-3).astype("<f4").tobytes()
