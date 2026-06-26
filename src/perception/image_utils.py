import numpy as np
from sensor_msgs.msg import Image


def _image_data_buffer(msg: Image) -> np.ndarray:
    data = msg.data
    if isinstance(data, (bytes, bytearray, memoryview)):
        return np.frombuffer(data, dtype=np.uint8)
    if hasattr(data, "buffer"):
        return np.frombuffer(data.buffer, dtype=np.uint8)
    return np.frombuffer(bytes(data), dtype=np.uint8)


def to_bgr_numpy(frame: np.ndarray) -> np.ndarray:
    """Return a contiguous uint8 HWC BGR array from a decoded or cv_bridge frame."""
    arr = np.asarray(frame)
    if arr.size == 0:
        raise ValueError("empty image frame")

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"unsupported image shape: {arr.shape}")

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            scale = 255.0 if arr.size and float(np.nanmax(arr)) <= 1.0 else 1.0
            arr = (arr * scale).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)

    return np.ascontiguousarray(arr)


def ros_image_to_bgr(msg: Image) -> np.ndarray | None:
    if msg.height == 0 or msg.width == 0:
        return None

    encoding = (msg.encoding or "").lower()
    raw = _image_data_buffer(msg)
    h, w, step = msg.height, msg.width, msg.step
    if raw.size < h * step:
        return None

    channels = step // w if w else 0

    def read_planar(ch: int) -> np.ndarray:
        ch_bytes = w * ch
        if step == ch_bytes:
            return raw[: h * ch_bytes].reshape(h, w, ch)
        out = np.empty((h, w, ch), dtype=np.uint8)
        for row in range(h):
            start = row * step
            out[row] = raw[start : start + ch_bytes].reshape(w, ch)
        return out

    try:
        if encoding in ("bgra8", "rgba8") or channels == 4:
            bgr = read_planar(4)[:, :, :3]
        elif encoding == "rgb8":
            bgr = read_planar(3)[:, :, ::-1]
        elif encoding in ("bgr8", "8uc3") or channels == 3:
            bgr = read_planar(3)
        elif encoding in ("mono8", "8uc1") or channels == 1:
            if step == w:
                gray = raw[: h * w].reshape(h, w)
            else:
                gray = np.empty((h, w), dtype=np.uint8)
                for row in range(h):
                    gray[row] = raw[row * step : row * step + w]
            bgr = np.stack([gray, gray, gray], axis=-1)
        else:
            return None
    except (ValueError, IndexError):
        return None

    return to_bgr_numpy(bgr)


def ros_image_to_depth(msg: Image) -> np.ndarray | None:
    if msg.height == 0 or msg.width == 0:
        return None

    encoding = (msg.encoding or "").lower()
    raw = _image_data_buffer(msg)
    h, w, step = msg.height, msg.width, msg.step
    if raw.size < h * step:
        return None

    if encoding in ("32fc1", "32fc"):
        row_bytes = w * 4
        if step == row_bytes:
            depth = raw[: h * row_bytes].view(np.float32).reshape(h, w)
        else:
            depth = np.empty((h, w), dtype=np.float32)
            for row in range(h):
                start = row * step
                depth[row] = raw[start : start + row_bytes].view(np.float32).reshape(w)
        return np.ascontiguousarray(depth.copy())

    if encoding in ("16uc1", "mono16"):
        row_bytes = w * 2
        if step == row_bytes:
            depth_mm = raw[: h * row_bytes].view(np.uint16).reshape(h, w)
        else:
            depth_mm = np.empty((h, w), dtype=np.uint16)
            for row in range(h):
                start = row * step
                depth_mm[row] = raw[start : start + row_bytes].view(np.uint16).reshape(w)
        return np.ascontiguousarray(depth_mm.astype(np.float32) / 1000.0)

    return None
