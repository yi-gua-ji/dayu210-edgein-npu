"""PC screen capture and change detection for continuous environment awareness."""
import numpy as np
from PIL import ImageGrab

# Small grayscale thumbnail: robust to cursor blink / compression noise.
GRAB_W, GRAB_H = 64, 36


class ScreenWatcher:
    def __init__(self, threshold=6.0, min_interval=5.0):
        self.threshold = threshold
        self.min_interval = min_interval
        self.prev = None
        self.last_trigger = 0.0

    def grab(self):
        img = ImageGrab.grab().convert("RGB").resize((GRAB_W, GRAB_H))
        return np.asarray(img, dtype=np.float32)

    def changed(self, now):
        """Return True when the screen changed enough to warrant a reload."""
        if now - self.last_trigger < self.min_interval:
            return False
        cur = self.grab()
        if self.prev is None:
            self.prev = cur
            return False
        diff = float(np.mean(np.abs(cur - self.prev)))
        self.prev = cur
        if diff > self.threshold:
            self.last_trigger = now
            return True
        return False

    def capture_full(self):
        return ImageGrab.grab().convert("RGB")
