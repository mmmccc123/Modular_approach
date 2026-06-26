import cv2
import numpy as np
from ultralytics import YOLO

FREE_SPACE_CLASSES = {"road", "sidewalk", "floor", "ground"}
_seg_model = None


def init_free_space_model(weights: str = "yolo11m-seg.pt"):
    global _seg_model
    _seg_model = YOLO(weights)


def get_seg_model():
    return _seg_model


def get_free_space(frame):
    global _seg_model
    if _seg_model is None: init_free_space_model()

    free_mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
    results = _seg_model(frame, verbose=False)
    if not results or results[0].masks is None:
        return free_mask

    names = results[0].names
    for i, cls_id in enumerate(results[0].boxes.cls):
        label = names[int(cls_id)]
        if label not in FREE_SPACE_CLASSES:
            continue
        mask = results[0].masks.data[i].cpu().numpy()
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
        free_mask = cv2.bitwise_or(free_mask, (mask > 0.5).astype(np.uint8))

    return free_mask
