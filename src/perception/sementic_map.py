import numpy as np
from collections import defaultdict


class sementic_map:
    def __init__(self):
        self.point = {}
        self.point_cnt = 0
        self.label_index = defaultdict(list)

    def add_detection(self, world_pos, label, confidence):
        self.point[self.point_cnt] = {
            "pos": np.asarray(world_pos).tolist(),
            "label": label,
            "confidence": float(confidence),
        }
        self.label_index[label].append(self.point_cnt)
        self.point_cnt += 1

    def nearest_obj(self, label, robot_pos):
        positions = []
        for p in self.label_index.get(label, []):
            positions.append(self.point[p]["pos"])

        if not positions:
            return None

        robot = np.array(robot_pos)
        positions_np = np.array(positions)
        dists = np.linalg.norm(positions_np - robot, axis=1)
        index = np.argmin(dists)

        return {"position": positions[index], "distance": round(float(dists[index]), 2)}
