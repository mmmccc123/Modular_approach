import numpy as np


class task_planner:
    def __init__(self, sementic_map, scene_graph):
        self.sementic_map = sementic_map
        self.scene_graph = scene_graph

    def resolve_target(self, target, object_map, robot_pos):
        candidiates = []

        for target_id, obj in object_map.items():
            if target.get("class") and obj["class"] != target["class"]:
                continue
            candidiates.append((target_id, obj))

        if not candidiates:
            return None

        if target.get("landmark"):
            landmark_ids = [
                target_id
                for target_id, obj in object_map.items()
                if obj["class"] == target["landmark"]
            ]
            if landmark_ids:
                landmark_pos = np.array(object_map[landmark_ids[0]]["world_pos"])
                candidiates.sort(
                    key=lambda c: np.linalg.norm(
                        np.array(c[1]["world_pos"]) - landmark_pos
                    )
                )
            else:
                candidiates.sort(
                    key=lambda c: np.linalg.norm(
                        np.array(c[1]["world_pos"]) - np.array(robot_pos)
                    )
                )
        else:
            candidiates.sort(
                key=lambda c: np.linalg.norm(
                    np.array(c[1]["world_pos"]) - np.array(robot_pos)
                )
            )

        best_id, best_obj = candidiates[0]
        return {
            "track_id": best_id,
            "pos": best_obj["world_pos"],
            "class": best_obj["class"],
        }

    def get_current_goal(self, task_memory, obj_map, robot_pos):
        task = task_memory.current
        if task is None:
            return None

        resolved = self.resolve_target(task.target, obj_map, robot_pos)
        if resolved is None:
            return {"status": "target_not_found", "task": task.action}

        return {
            "status": "ready",
            "action": task.action,
            "goal_pos": resolved["pos"],
            "goal_track_id": resolved["track_id"],
            "constraints": task.constraints,
        }
