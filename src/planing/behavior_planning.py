import numpy as np
from enum import Enum

class Behavior(Enum):
    DRIVE        = "drive"
    SLOW_DOWN    = "slow_down"
    YIELD        = "yield"
    STOP         = "stop"
    AVOID_OBJECT = "avoid_object"


class behavior_planer():
    def __init__(self ):
        self.stop_dist  = stop_dist
        self.slow_dist  = slow_dist
        self.yield_dist = yield_dist 

    def decide(self):
        robot = np.array(robot_pos , object_map)
        cloest_dynamic = None
        min_dist = float("inf")


        dynamic_classes = {"person", "car", "bicycle", "motorcycle", "dog"}

        for target_id, obj in object_map.items():
            if obj["class"] not in dynamic_classes:
                continue
            dist = np.linalg.norm(np.array(obj["world_pos"]) -robot)
            if dist < min_dist:
                min_dist = dist
                cloest_dynamic = obj
      
        if cloest_dynamic and "avoid people" in constraints and cloest_dynamic["class"] == "person":
            if min_dist < self.yield_dist:
                return Behavioir.AVOID_OBJECT , cloest_dynamic
        if cloest_dynamic is None:
            return Behavioir.DRIVE . None

        if  min_dist < self.stop_dist:
            return Behavior.STOP, closest_dynamic
        elif min_dist < self.yield_dist:
            return Behavior.YIELD, closest_dynamic
        elif min_dist < self.slow_dist:
            return Behavior.SLOW_DOWN, closest_dynamic
        else:
            return Behavior.DRIVE, None
        

