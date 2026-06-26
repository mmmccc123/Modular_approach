import json
import time

import cv2
import numpy as np
from ultralytics import YOLO

from map_nav_perception import init_grid_map
from map_nav_perception.ASM import process_semantic_map_array
from map_nav_perception.visualize import (
    render_grid_map_viz,
    render_layer_u8,
    render_semantic_map,
    to_occupancy_grid_data,
)

from .cosmos_client import load_settings
from .env_percep import get_free_space, get_seg_model, init_free_space_model
from .slam_tracker import SlamTracker


model = None
object_map = {}
intrinsics = (527.8, 527.8, 637.9, 360.0)
slam_tracker = None
grid_map_tracker = None
settings = {}
_asm_tick_counter = 0


# actually As i have /odom, i have to use EKF to use both  


def pixel_to_3d(cx, cy, depth_val, fx, fy, ppx, ppy):
    """Convert 2D pixel + depth → 3D point in camera frame"""
    x = (cx - ppx) * depth_val / fx
    y = (cy - ppy) * depth_val / fy
    z = depth_val
    return np.array([x, y, z, 1.0])   # homogeneous


def detection_to_world(cx, cy, depth_val, Twc, camera_intrinsics):
    fx, fy, ppx, ppy = camera_intrinsics

    # 3D point in camera space
    P_cam = pixel_to_3d(cx, cy, depth_val, fx, fy, ppx, ppy)

    # Transform to world/map frame using SLAM pose
    P_world = Twc @ P_cam   # 4x4 @ 4x1

    return P_world[:3]       # (x, y, z) in map coordinates


class DepthMap:
    """Wraps a depth image (meters) with ZED-style get_value(cx, cy)."""

    def __init__(self, depth_array: np.ndarray):
        depth = depth_array.astype(np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        self.data = np.where((depth >= 0.2) & (depth <= 20.0), depth, 0.0)

    def get_value(self, cx: int, cy: int):
        h, w = self.data.shape[:2]
        cx = int(np.clip(cx, 0, w - 1))
        cy = int(np.clip(cy, 0, h - 1))
        return 0, float(self.data[cy, cx])


def intrinsics_for_frame(frame: np.ndarray):
    """Scale camera intrinsics when the image size differs from settings."""
    cam = settings.get("camera", {})
    base_w = cam.get("width", frame.shape[1])
    base_h = cam.get("height", frame.shape[0])
    h, w = frame.shape[:2]
    fx, fy, ppx, ppy = intrinsics
    sx, sy = w / base_w, h / base_h
    return fx * sx, fy * sy, ppx * sx, ppy * sy


def update_intrinsics_from_camera_info(msg):
    global intrinsics
    intrinsics = (
        msg.k[0],
        msg.k[4],
        msg.k[2],
        msg.k[5],
    )
    cam = settings.setdefault("camera", {})
    cam["fx"] = intrinsics[0]
    cam["fy"] = intrinsics[1]
    cam["cx"] = intrinsics[2]
    cam["cy"] = intrinsics[3]
    cam["width"] = msg.width
    cam["height"] = msg.height


def init_perception():
    global model, intrinsics, slam_tracker, grid_map_tracker, settings
    settings = load_settings()
    model = YOLO(settings.get("yolo_weights", "yolo11m.pt"))
    init_free_space_model(settings.get("yolo_seg_weights", "yolo11m-seg.pt"))
    slam_tracker = SlamTracker(settings)
    grid_map_tracker = init_grid_map(settings, seg_model=get_seg_model()) # MapNav model get segmentation model here
    cam = settings.get("camera", {})
    intrinsics = (
        cam.get("fx", 527.8),
        cam.get("fy", 527.8),
        cam.get("cx", 637.9),
        cam.get("cy", 360.0),
    )


def get_center(box):
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    return (x1 + x2) // 2, (y1 + y2) // 2


def valid_depth(dist):
    return not np.isnan(dist) and 0 < dist <= 40.0


def tick(left_frame, right_frame, depth, tf_buffer=None):
    global object_map

    #update tf?
    if tf_buffer is not None and slam_tracker is not None:
        slam_tracker.update_from_tf(tf_buffer)

    # Get twc and pose from /odom SO basically when using simulation, this is calculating nothing but just transform
    twc, pose_obs = slam_tracker.process(left_frame, right_frame, time.time())

    # get just constant
    frame_intrinsics = intrinsics_for_frame(left_frame)

    # Do YOLO Detection (doesnt need to do here)
    results = model.track(left_frame, persist=True, tracker="bytetrack.yaml")

    # DO SEGMENTATION (doent need to do here)
    # free_mask = get_free_space(left_frame)

    for box in results[0].boxes:
        if box.id is None:
            continue
        cx, cy = get_center(box)
        _, dist = depth.get_value(cx, cy)
        if not valid_depth(dist):
            continue
        world_pos = detection_to_world(cx, cy, dist, twc, frame_intrinsics)
        label = results[0].names[int(box.cls)]
        object_map[int(box.id)] = {
            "class": label,
            "world_pos": world_pos.tolist(),
            "depth_m": dist,
        }

    # DO  what????
    grid_map_summary = None
    if grid_map_tracker is not None:
        if pose_obs is None:
            pose_obs = [0.0, 0.0, 0.0]

        # it only gets sigle frame as it uses depth / with given sengmentation, it does somehting
        abs_pose = slam_tracker.get_abs_semexp_pose()
        grid_map_summary = grid_map_tracker.update(         #update maps for every tick
            left_frame,
            depth.data,
            pose_obs,
            eve_angle=0.0,
            abs_pose_cm_deg=abs_pose,
        )
        grid_map_summary = grid_map_for_viz(grid_map_summary)


    
    # this is just for logging in terminal
    return {
        "robot_pos": twc[:3, 3].tolist(),
        "odom_xy_yaw": (
            list(slam_tracker._odom_xyyaw)
            if slam_tracker and slam_tracker._odom_xyyaw is not None
            else None
        ),
        "object_map": object_map,
        "free_mask": free_mask,
        "grid_map": grid_map_summary,
    }


def grid_map_for_viz(grid_map_summary: dict | None) -> dict | None:
    global _asm_tick_counter
    if grid_map_summary is None: return None
    
    obstacle = grid_map_summary.get("obstacle_map")
    explored = grid_map_summary.get("explored_map")
    if obstacle is None or explored is None: return grid_map_summary


    # draw binary occupency array using np.clip
    pose = grid_map_summary.get("pose_cm_deg")
    res = grid_map_summary.get("resolution_cm", 5)
    grid_map_summary["viz_bgr"] = render_grid_map_viz(obstacle, explored, pose, res)
    grid_map_summary["obstacle_u8"] = render_layer_u8(obstacle)
    grid_map_summary["explored_u8"] = render_layer_u8(explored)
    grid_map_summary["occupancy_data"] = to_occupancy_grid_data( obstacle, explored, res / 100.0 )


    # draw color using sementic channel on occupency grid
    map_nav_cfg = settings.get("map_nav", {})
    semantic_map = grid_map_summary.get("semantic_map")
    if semantic_map is not None:
        sem_rgb = render_semantic_map(semantic_map, obstacle, explored)
        grid_map_summary["sem_map_rgb"] = sem_rgb
        grid_map_summary["sem_map_bgr"] = cv2.cvtColor(sem_rgb, cv2.COLOR_RGB2BGR)

        asm_enabled = map_nav_cfg.get("asm_label_enabled", True)
        asm_every_n = max(1, int(map_nav_cfg.get("asm_label_every_n", 5)))
        _asm_tick_counter += 1

        #Using segmentation index, get annotated Map
        if asm_enabled and (_asm_tick_counter % asm_every_n == 0):
            labeled_rgb, labels, objects = process_semantic_map_array(sem_rgb)
            grid_map_summary["labeled_sem_map_bgr"] = cv2.cvtColor( labeled_rgb, cv2.COLOR_RGB2BGR)
            grid_map_summary["semantic_labels"] = labels
            grid_map_summary["detected_objects"] = sorted(set(objects))

    return grid_map_summary


def _serialize_grid_map(grid_map):
    if grid_map is None:
        return None
    return {
        "map_size": grid_map.get("map_size"),
        "resolution_cm": grid_map.get("resolution_cm"),
        "obstacle_ratio": grid_map.get("obstacle_ratio"),
        "explored_ratio": grid_map.get("explored_ratio"),
        "pose_cm_deg": grid_map.get("pose_cm_deg"),
        "detected_objects": grid_map.get("detected_objects", []),
    }


def bundle_to_json(bundle: dict) -> str:
    payload = {
        "robot_pos": bundle.get("robot_pos"),
        "odom_xy_yaw": bundle.get("odom_xy_yaw"),
        "object_map": bundle.get("object_map"),
        "grid_map": _serialize_grid_map(bundle.get("grid_map")),
    }

    free_mask = bundle.get("free_mask")
    if free_mask is not None:
        payload["free_mask"] = {
            "shape": list(free_mask.shape),
            "free_ratio": float(np.mean(free_mask > 0)),
        }

    return json.dumps(payload, indent=2)


def run_offline_tick():
    init_perception()
    h = settings.get("camera", {}).get("height", 720)
    w = settings.get("camera", {}).get("width", 1280)
    blank = np.zeros((h, w, 3), dtype=np.uint8)
    depth = DepthMap(np.ones((h, w), dtype=np.float32) * 5.0)
    return tick(blank, blank, depth)
