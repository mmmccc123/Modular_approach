import heapq
import numpy as np

class GridAStar:
    def __init__(self, grid_resolution=0.2):
        self.res = grid_resolution

    def world_to_grid(self, pos, origin):
        return (int((pos[0] - origin[0]) / self.res),
                int((pos[2] - origin[2]) / self.res))

    def grid_to_world(self, cell, origin):
        return (cell[0] * self.res + origin[0], 0, cell[1] * self.res + origin[2])

    def plan(self, occupancy_grid, start_cell, goal_cell):
        """occupancy_grid: 2D numpy array, 0=free, 1=occupied"""
        h, w = occupancy_grid.shape
        open_set = [(0, start_cell)]
        came_from = {}
        g_score = {start_cell: 0}

        def heuristic(a, b):
            return np.hypot(a[0]-b[0], a[1]-b[1])

        neighbors = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == goal_cell:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                return path[::-1]

            for dx, dy in neighbors:
                nx, ny = current[0]+dx, current[1]+dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                if occupancy_grid[ny, nx] == 1:
                    continue

                step_cost = np.hypot(dx, dy)
                tentative_g = g_score[current] + step_cost

                if (nx, ny) not in g_score or tentative_g < g_score[(nx, ny)]:
                    g_score[(nx, ny)] = tentative_g
                    f = tentative_g + heuristic((nx, ny), goal_cell)
                    heapq.heappush(open_set, (f, (nx, ny)))
                    came_from[(nx, ny)] = current

        return None  # no path found



def preferred_route():
    goal_x , goal_y , goal_theta = traj[-1]
    desired_theta  = np.arctan2(goal[1]- goal_y , goal[0]- goal_x)
    heading_error = abs( np.arctan2(
        np.sin(np.sin(goal_theta  - desired_theta ) ),
        np.cos(goal_theta  - desired_theta ),
    ))




class DWAPlanner:
    def __init__(self, max_speed=2, max_yaw_rate=1.0, dt=0.1, predict_time=2.0):
        self.max_speed = max_speed
        self.max_yaw_rate = max_yaw_rate
        self.dt = dt
        self.predict_time = predict_time

    def preferred_route(self, traj ,goal):
        goal_x , goal_y , goal_theta = traj[-1]
        desired_theta  = np.arctan2(goal[1]- goal_y , goal[0]- goal_x)
        heading_error = abs( np.arctan2(
            np.sin(np.sin(goal_theta  - desired_theta ) ),
            np.cos(goal_theta  - desired_theta ),
        ))
        return heading_error



    def simulate(self, x, y, theta, v, w):
        traj = []
        try:
            for _ in range(int(self.predict_time / self.dt)):
                x += v * np.cos(theta) * self.dt
                y += v * np.sin(theta) * self.dt
                theta += w * self.dt
                traj.append((x, y, theta))
        except:
            print("Theta value is wrong falling to EXCEPTION")
            theta = 0
            for _ in range(int(self.predict_time / self.dt)):
                x += v * np.cos(theta) * self.dt
                y += v * np.sin(theta) * self.dt
                theta += w * self.dt
                traj.append((x, y, theta))
        return traj


    def score_trajectory(self, traj, goal, obstacles, behavior):
        if behavior.name == "STOP":
            return -1e9 if traj[-1] else 0

        goal_dist = np.hypot(traj[-1][0]-goal[0], traj[-1][1]-goal[1])

        clearance = float("inf")
        if not obstacles: return
        # print(obstacles)
        for p in traj:
            # print(f"p0 = {p}]")
            for o in obstacles:
                # print(f"o0 = {o}]")
                dist = np.hypot(p[0]-o[0], p[1]-o[1])
                if dist < clearance:
                    clearance = dist

        # if there were no obstacles, treat as plenty of space
        if clearance == float("inf"):
            clearance = 10.0
        if clearance < 0.5:
            return -1e9  # collision risk, reject

        speed_factor = 1.0 if behavior.name == "DRIVE" else 0.3

        heading_error = self.preferred_route(traj, goal)
        return (speed_factor * (1.0 / (goal_dist + 0.1)) 
                + 0.5 * clearance 
                - 0.3* heading_error
        )

    def plan(self, robot_state, goal, obstacles, behavior):
        x, y, theta = robot_state
        best_score = -float("inf")
        best_cmd = (0.0, 0.0)

        v_samples = np.linspace(0, self.max_speed, 5)
        w_samples = np.linspace(-self.max_yaw_rate, self.max_yaw_rate, 9)

        for v in v_samples:
            for w in w_samples:
                traj = self.simulate(x, y, theta, v, w)
                score = self.score_trajectory(traj, goal, obstacles, behavior)
                if score > best_score:
                    best_score = score
                    best_cmd = (v, w)

        return best_cmd  # (linear_velocity, angular_velocity)


