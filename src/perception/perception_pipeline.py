import json
import time

import numpy as np
from ultralytics import YOLO

from .cosmos_client import load_settings, query_cosmos
from .depth_utils import DepthMap
from .env_percep import get_free_space, init_free_space_model
from .instruction_parse import task_memory
from .scene_graph import make_topolical_map
from .sementic_map import sementic_map
from .slam_tracker import SlamTracker
from .transform import detection_to_world

model = None
memory = task_memory()
semantic_map = sementic_map()
object_map = {}
intrinsics = (527.8, 527.8, 637.9, 360.0)
slam_tracker = None
settings = {}


def init_perception():
    global model, intrinsics, slam_tracker, settings
    settings = load_settings()
    model = YOLO(settings.get("yolo_weights", "yolo11m.pt"))
    init_free_space_model(settings.get("yolo_seg_weights", "yolo11m-seg.pt"))
    slam_tracker = SlamTracker(settings)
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


def load_instruction_from_cosmos(instruction: str, image_path: str = None) -> dict:
    result = query_cosmos(
        prompt=instruction,
        image_path=image_path,
        mode=settings.get("cosmos_mode"),
        fixture_name=settings.get("cosmos_fixture"),
        reasoning=True,
    )
    parsed = result.get("parsed_instruction") or {"action": "unknown", "raw": instruction}
    memory.load_instruction(parsed)
    memory.start_next()
    return result


def tick(left_frame, right_frame, depth, Twc, instruction=None, image_path=None):
    global object_map

    results = model.track(left_frame, persist=True, tracker="bytetrack.yaml")

    for box in results[0].boxes:
        if box.id is None:
            continue
        cx, cy = get_center(box)
        _, dist = depth.get_value(cx, cy)
        if not valid_depth(dist):
            continue
        world_pos = detection_to_world(cx, cy, dist, Twc, intrinsics)
        label = results[0].names[int(box.cls)]
        object_map[int(box.id)] = {
            "class": label,
            "world_pos": world_pos.tolist(),
            "depth_m": dist,
        }
        semantic_map.add_detection(world_pos, label, float(box.conf))

    scene = make_topolical_map(object_map)
    free_mask = get_free_space(left_frame)

    cosmos_result = None
    if instruction:
        cosmos_result = load_instruction_from_cosmos(instruction, image_path=image_path)

    return {
        "robot_pos": Twc[:3, 3].tolist(),
        "object_map": object_map,
        "scene_graph": scene,
        "free_mask": free_mask,
        "semantic_map": semantic_map,
        "current_task": memory.current,
        "task_status": memory.status_report(),
        "cosmos_result": cosmos_result,
    }


def _serialize_cosmos(cosmos_result):
    if cosmos_result is None:
        return None
    return {
        "mode": cosmos_result.get("mode"),
        "fixture": cosmos_result.get("fixture"),
        "parsed_instruction": cosmos_result.get("parsed_instruction"),
        "content": (cosmos_result.get("content") or "")[:500],
    }


def bundle_to_json(bundle: dict) -> str:
    payload = {
        "robot_pos": bundle.get("robot_pos"),
        "object_map": bundle.get("object_map"),
        "scene_graph": bundle.get("scene_graph"),
        "task_status": bundle.get("task_status"),
        "cosmos_result": _serialize_cosmos(bundle.get("cosmos_result")),
    }

    task = bundle.get("current_task")
    if task is not None:
        payload["current_task"] = {
            "action": task.action,
            "target": task.target,
            "status": task.status,
        }

    free_mask = bundle.get("free_mask")
    if free_mask is not None:
        payload["free_mask"] = {
            "shape": list(free_mask.shape),
            "free_ratio": float(np.mean(free_mask > 0)),
        }

    smap = bundle.get("semantic_map")
    if smap is not None:
        payload["semantic_map"] = {
            "point_count": smap.point_cnt,
            "labels": list(smap.label_index.keys()),
        }

    return json.dumps(payload, indent=2)


def run_offline_tick(instruction: str = None):
    init_perception()
    h = settings.get("camera", {}).get("height", 720)
    w = settings.get("camera", {}).get("width", 1280)
    blank = np.zeros((h, w, 3), dtype=np.uint8)
    depth = DepthMap(np.ones((h, w), dtype=np.float32) * 5.0)
    instruction = instruction or settings.get("navigation_instruction")
    return tick(blank, blank, depth, np.eye(4), instruction=instruction)
