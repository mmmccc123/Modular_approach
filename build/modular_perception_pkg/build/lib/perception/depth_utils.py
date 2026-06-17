import numpy as np


class DepthMap:
    """Wraps a depth image (meters) with ZED-style get_value(cx, cy)."""

    def __init__(self, depth_array: np.ndarray):
        self.data = depth_array.astype(np.float32)

    def get_value(self, cx: int, cy: int):
        h, w = self.data.shape[:2]
        cx = int(np.clip(cx, 0, w - 1))
        cy = int(np.clip(cy, 0, h - 1))
        return 0, float(self.data[cy, cx])
