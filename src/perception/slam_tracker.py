import math

import numpy as np

try:
    import orbslam3
except ImportError:
    orbslam3 = None


def quaternion_to_yaw(q) -> float:
    """Yaw (rad) from geometry_msgs quaternion (x, y, z, w)."""
    x, y, z, w = q.x, q.y, q.z, q.w
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(siny_cosp, cosy_cosp))


def normalize_angle_rad(angle: float) -> float:
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def ros_yaw_to_semexp_heading_deg(yaw_rad: float, offset_deg: float = 90.0) -> float:
    return float(offset_deg - np.degrees(yaw_rad))


def odom_to_twc(
    x_m: float,
    y_m: float,
    yaw_rad: float,
    camera_offset=None,
) -> np.ndarray:
    twb = np.eye(4, dtype=np.float64)
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    twb[0, 0] = c
    twb[0, 1] = -s
    twb[1, 0] = s
    twb[1, 1] = c
    twb[0, 3] = x_m
    twb[1, 3] = y_m

    if not camera_offset:
        return twb

    ox = camera_offset.get("x", 0.0)
    oy = camera_offset.get("y", 0.0)
    oz = camera_offset.get("z", 0.0)
    cam = np.eye(4, dtype=np.float64)
    cam[0, 3] = ox
    cam[1, 3] = oy
    cam[2, 3] = oz
    return twb @ cam


class PoseTracker:
    """Pose for perception: stub, wheel odometry / TF, or optional ORB-SLAM3."""

    def __init__(self, settings: dict):
        self.mode = settings.get("pose_mode", settings.get("slam_mode", "stub"))
        self.odom_frame = settings.get("odom_frame", "odom")
        self.base_frame = settings.get("base_frame", "base_link")
        self.camera_offset = settings.get( "camera_offset", {"x": 0.1, "y": 0.0, "z": 0.3})
        self.heading_offset_deg = settings.get("heading_offset_deg", 90.0)
        self.slam = None
        self._odom_xyyaw = None
        self._odom_origin = None
        self._prev_process_xyyaw = None
        self._last_abs_semexp_pose = [0.0, 0.0, 0.0]

        if self.mode == "orbslam3" and orbslam3 is not None:
            vocab = settings.get("orbslam_vocab", "Vocabulary/ORBvoc.txt")
            config = settings.get("orbslam_config", "config.yaml")
            sensor = getattr(orbslam3.Sensor, "STEREO_INERTIAL", None)
            self.slam = orbslam3.System(vocab, config, sensor)
            self.slam.initialize()

    def set_odom(self, x_m: float, y_m: float, yaw_rad: float):
        self._odom_xyyaw = (float(x_m), float(y_m), float(yaw_rad))
        if self._odom_origin is None:
            self._odom_origin = self._odom_xyyaw

    def update_from_tf(self, tf_buffer, timeout_sec: float = 0.1) -> bool:
        
        # when the mode is stub
        if self.mode != "odom" or tf_buffer is None: return False

        try:
            from rclpy.duration import Duration
            from rclpy.time import Time

            transform = tf_buffer.lookup_transform(
                self.odom_frame,
                self.base_frame,
                Time(),
                timeout=Duration(seconds=timeout_sec),
            )
        except Exception:
            return False

        t = transform.transform.translation
        yaw = quaternion_to_yaw(transform.transform.rotation)
        self.set_odom(t.x, t.y, yaw)
        return True

    def _abs_semexp_pose(self, x_m: float, y_m: float, yaw_rad: float):
        ox, oy, _ = self._odom_origin or (0.0, 0.0, 0.0)
        return [
            (x_m - ox) * 100.0,
            (y_m - oy) * 100.0,
            ros_yaw_to_semexp_heading_deg(yaw_rad, self.heading_offset_deg),
        ]

    def get_abs_semexp_pose(self):
        return list(self._last_abs_semexp_pose)

    def process(self, left_image=None, right_image=None, timestamp=None):
        """Return (Twc 4x4, pose_obs [dx_cm, dy_cm, dtheta_rad])."""

        #using orb Slam (need left and right)
        if self.slam is not None:
            self.slam.process_image_stereo(left_image, right_image, timestamp or 0.0)
            tcw = self.slam.get_tracking_state()
            if tcw is not None:
                return np.linalg.inv(tcw), [0.0, 0.0, 0.0]

        #when not using orbslam, it goes here and return twc and pose obs  form odom
        if self.mode == "odom" and self._odom_xyyaw is not None:
            return self._pose_from_odom()

        # error case
        return np.eye(4), [0.0, 0.0, 0.0]

    def _pose_from_odom(self):
        x, y, yaw = self._odom_xyyaw
        twc = odom_to_twc(x, y, yaw, self.camera_offset)
        self._last_abs_semexp_pose = self._abs_semexp_pose(x, y, yaw)

        if self._prev_process_xyyaw is None:
            self._prev_process_xyyaw = self._odom_xyyaw
            return twc, [0.0, 0.0, 0.0]

        px, py, pyaw = self._prev_process_xyyaw
        dx_world = x - px
        dy_world = y - py
        dyaw = normalize_angle_rad(yaw - pyaw)

        c, s = np.cos(pyaw), np.sin(pyaw)
        dx_forward = dx_world * c + dy_world * s
        dy_lateral = -dx_world * s + dy_world * c

        self._prev_process_xyyaw = self._odom_xyyaw
        # SemExp pose_obs: [dx_cm, dy_cm, dtheta_rad]
        return twc, [dx_forward , -dy_lateral , dyaw]


SlamTracker = PoseTracker
