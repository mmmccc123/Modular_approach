import numpy as np
from enum import Enum


class Behavior(Enum):
    DRIVE = "drive"
    SLOW_DOWN = "slow_down"
    YIELD = "yield"
    STOP = "stop"
    AVOID_OBJECT = "avoid_object"


class behavior_planer:
    def __init__(self, stop_dist=1.0, slow_dist=3.0, yield_dist=5.0):
        self.stop_dist = stop_dist
        self.slow_dist = slow_dist
        self.yield_dist = yield_dist

    def decide(self, robot_pos, object_map, constraints=None):
        constraints = constraints or []
        robot = np.array(robot_pos)
        closest_dynamic = None
        min_dist = float("inf")

        dynamic_classes = {"person", "car", "bicycle", "motorcycle", "dog"}

        for _, obj in object_map.items():
            if obj["class"] not in dynamic_classes:
                continue
            dist = np.linalg.norm(np.array(obj["world_pos"]) - robot)
            if dist < min_dist:
                min_dist = dist
                closest_dynamic = obj

        if closest_dynamic and "avoid people" in constraints and closest_dynamic["class"] == "person":
            if min_dist < self.yield_dist:
                return Behavior.AVOID_OBJECT, closest_dynamic
        if closest_dynamic is None:
            return Behavior.DRIVE, None

        if min_dist < self.stop_dist:
            return Behavior.STOP, closest_dynamic
        if min_dist < self.yield_dist:
            return Behavior.YIELD, closest_dynamic
        if min_dist < self.slow_dist:
            return Behavior.SLOW_DOWN, closest_dynamic
        return Behavior.DRIVE, None
