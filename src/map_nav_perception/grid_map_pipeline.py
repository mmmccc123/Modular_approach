"""Bridge perception RGB-D + YOLO-seg into SemExp Semantic_Mapping."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import torch

from .constant import coco_categories_mapping
from .model import Semantic_Mapping


def _hfov_from_intrinsics(cam: dict, frame_w: int) -> float:
    fx = cam.get("fx", 527.8)
    base_w = cam.get("width", frame_w)
    fx_scaled = fx * (frame_w / base_w)
    return float(2.0 * np.degrees(np.arctan(frame_w / (2.0 * fx_scaled))))


def build_map_nav_args(settings: dict, device: torch.device) -> SimpleNamespace:
    cfg = settings.get("map_nav", {})
    cam = settings.get("camera", {})
    frame_h = cfg.get("frame_height", 480)
    frame_w = cfg.get("frame_width", 640)
    hfov = cfg.get("hfov") or _hfov_from_intrinsics(cam, frame_w)
    return SimpleNamespace(
        device=device,
        frame_height=frame_h,
        frame_width=frame_w,
        map_resolution=cfg.get("map_resolution", 5),
        global_downscaling=cfg.get("global_downscaling", 1),
        map_size_cm=cfg.get("map_size_cm", 2400),
        vision_range=cfg.get("vision_range", 100),
        hfov=hfov,
        du_scale=cfg.get("du_scale", 1),
        cat_pred_threshold=cfg.get("cat_pred_threshold", 5.0),
        exp_pred_threshold=cfg.get("exp_pred_threshold", 1.0),
        map_pred_threshold=cfg.get("map_pred_threshold", 1.0),
        num_sem_categories=cfg.get("num_sem_categories", 16),
        num_processes=1,
        camera_height=cfg.get("camera_height", cam.get("height_m", 0.30)),
    )


def semantic_channels_from_seg(frame_bgr, seg_model, num_categories: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    sem = np.zeros((num_categories, h, w), dtype=np.float32)
    if seg_model is None:
        return sem

    results = seg_model(frame_bgr, verbose=False)
    if not results or results[0].masks is None:
        return sem

    for i, cls_id in enumerate(results[0].boxes.cls):
        channel = coco_categories_mapping.get(int(cls_id))
        if channel is None or channel >= num_categories:
            continue
        mask = results[0].masks.data[i].cpu().numpy()
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        sem[channel] = np.maximum(sem[channel], mask)

    return sem


def build_obs_tensor(
    rgb_bgr: np.ndarray,
    depth_meters: np.ndarray,
    semantic_channels: np.ndarray,
    args: SimpleNamespace,
    device: torch.device,
) -> torch.Tensor:
    h, w = args.frame_height, args.frame_width
    rgb = cv2.resize(rgb_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    depth = depth_meters.astype(np.float32)
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    depth = np.where((depth >= 0.2) & (depth <= 20.0), depth, 0.0)
    depth_cm = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST) * 100.0

    num_sem = args.num_sem_categories
    resized = np.zeros((num_sem, h, w), dtype=np.float32)
    for ch in range(min(semantic_channels.shape[0], num_sem)):
        resized[ch] = cv2.resize(
            semantic_channels[ch],
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )

    obs = np.zeros((4 + num_sem, h, w), dtype=np.float32)
    obs[0:3] = rgb.transpose(2, 0, 1) / 255.0
    obs[3] = depth_cm
    obs[4:] = resized
    return torch.from_numpy(obs).unsqueeze(0).float().to(device)


# model.py wrapper for logging and publishign
class GridMapTracker:
    def __init__(self, settings: dict, seg_model=None):
        self.settings = settings
        self.device = torch.device(
            settings.get("map_nav", {}).get(
                "device",
                "cuda" if torch.cuda.is_available() else "cpu",
            )
        )
        self.args = build_map_nav_args(settings, self.device)
        self.seg_model = seg_model
        self.module = Semantic_Mapping(self.args).to(self.device) # HERE!!! it gets the class
        self.module.eval()

        ngc = 4 + self.args.num_sem_categories
        map_w = self.args.map_size_cm // self.args.map_resolution
        self.local_map = torch.zeros(1, ngc, map_w, map_w, device=self.device)
        self.local_pose = torch.zeros(1, 3, device=self.device)
        self._heading_seeded = False


    #actually this is just a wrapper
    def update(
        self,
        rgb_bgr: np.ndarray,
        depth_meters: np.ndarray,
        pose_obs,
        eve_angle: float = 0.0,
        abs_pose_cm_deg=None,
    ) -> dict:
        # SemExp integrates pose from deltas; only seed initial heading once from odom.
        if abs_pose_cm_deg is not None and not self._heading_seeded:
            self.local_pose[0, 2] = float(abs_pose_cm_deg[2])
            self._heading_seeded = True


        # it also does segmenation?
        sem = semantic_channels_from_seg( rgb_bgr, self.seg_model, self.args.num_sem_categories )
        obs = build_obs_tensor(rgb_bgr, depth_meters, sem, self.args, self.device)
        pose_obs_t = torch.tensor([pose_obs], dtype=torch.float32, device=self.device)
        eve_arr = np.array([eve_angle], dtype=np.float32)

        with torch.no_grad(): # in update function, it gets map
            _, self.local_map, self.map_stair, self.local_pose = self.module(
                obs,
                pose_obs_t,
                self.local_map,
                self.local_pose,
                eve_arr,
            )

        return self.summarize()

    def summarize(self) -> dict:
        obstacle = self.local_map[0, 0].detach().cpu().numpy()
        explored = self.local_map[0, 1].detach().cpu().numpy()
        semantic = self.local_map[0, 4:].detach().cpu().numpy()
        pose = self.local_pose[0].detach().cpu().numpy().tolist()
        return {
            "map_size": [int(obstacle.shape[0]), int(obstacle.shape[1])],
            "resolution_cm": self.args.map_resolution,
            "obstacle_ratio": float(np.mean(obstacle > 0.1)),
            "explored_ratio": float(np.mean(explored > 0.1)),
            "pose_cm_deg": pose,
            "obstacle_map": obstacle,
            "explored_map": explored,
            "semantic_map": semantic,
        }


def init_grid_map(settings: dict, seg_model=None) -> GridMapTracker | None:
    if not settings.get("map_nav", {}).get("enabled", True):
        return None
    return GridMapTracker(settings, seg_model=seg_model)
