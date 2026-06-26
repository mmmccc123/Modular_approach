"""Render Semantic_Mapping grid layers for display or ROS publishing."""

import cv2
import numpy as np

from .constant import color_palette


def _robot_cell(pose_cm_deg, map_h: int, map_w: int, resolution_cm: float):
    x_cm, y_cm, _ = pose_cm_deg
    col = int(map_w // 2 + x_cm / resolution_cm)
    row = int(map_h // 2 - y_cm / resolution_cm)
    return row, col


def render_grid_map_viz(
    obstacle_map: np.ndarray,
    explored_map: np.ndarray,
    pose_cm_deg=None,
    resolution_cm: float = 5.0,
) -> np.ndarray:
    """
    BGR image for visualization:
      black  = unknown
      dark gray = explored free space
      white  = obstacle
      blue circle = robot
    """
    obstacle = np.clip(obstacle_map, 0.0, 1.0) # making binary map!!!!!!!
    explored = np.clip(explored_map, 0.0, 1.0)

    h, w = obstacle.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)

    explored_mask = explored > 0.05
    obstacle_mask = obstacle > 0.1

    vis[explored_mask] = (70, 70, 70)
    vis[obstacle_mask] = (255, 255, 255)

    if pose_cm_deg is not None:
        row, col = _robot_cell(pose_cm_deg, h, w, resolution_cm)
        if 0 <= row < h and 0 <= col < w:
            cv2.circle(vis, (col, row), 4, (255, 0, 0), -1)
            cv2.circle(vis, (col, row), 6, (255, 255, 255), 1)

    return vis


def palette_rgb(category_index: int) -> tuple[int, int, int]:
    """Map coco semantic channel index (0=chair, 1=couch, ...) to RGB."""
    palette_index = category_index + 5
    r = int(color_palette[palette_index * 3 + 0] * 255)
    g = int(color_palette[palette_index * 3 + 1] * 255)
    b = int(color_palette[palette_index * 3 + 2] * 255)
    return (r, g, b)


def render_semantic_map(
    semantic_layers: np.ndarray,
    obstacle_map: np.ndarray,
    explored_map: np.ndarray,
    threshold: float = 0.1,
) -> np.ndarray:
    """
    Colorize accumulated semantic grid channels for ASM labeling.

    Returns an RGB image: black unknown, gray explored, white obstacle,
    semantic blobs painted with color_palette colors.
    """
    h, w = obstacle_map.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)

    explored_mask = explored_map > 0.05      #  getting bool array?
    obstacle_mask = obstacle_map > 0.1
    vis[explored_mask] = (70, 70, 70)        # projectng all gray pixel
    vis[obstacle_mask] = (255, 255, 255)

    if semantic_layers.ndim != 3 or semantic_layers.shape[0] == 0: return vis

    sem = semantic_layers.copy()
    sem[:, obstacle_mask] = 0.0
    best_ch = np.argmax(sem, axis=0)            # what is most dominat segmentation?
    best_val = np.max(sem, axis=0)
    for ch in range(sem.shape[0]):
        mask = (best_ch == ch) & (best_val > threshold)
        if not np.any(mask): continue
        vis[mask] = palette_rgb(ch)

    return vis


def render_layer_u8(layer: np.ndarray) -> np.ndarray:
    """Single-channel float map -> mono8 for ros image topic."""
    return (np.clip(layer, 0.0, 1.0) * 255).astype(np.uint8)


def to_occupancy_grid_data(
    obstacle_map: np.ndarray,
    explored_map: np.ndarray,
    resolution_m: float,
) -> list:
    """
  ROS OccupancyGrid convention:
    -1 unknown, 0 free, 100 occupied
    """
    obstacle = obstacle_map > 0.1
    explored = explored_map > 0.05
    data = []
    h, w = obstacle.shape
    for row in range(h):
        for col in range(w):
            if obstacle[row, col]:
                data.append(100)
            elif explored[row, col]:
                data.append(0)
            else:
                data.append(-1)
    return data
