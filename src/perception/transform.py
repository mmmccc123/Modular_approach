import numpy as np

try:
    import orbslam3
except ImportError:
    orbslam3 = None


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




