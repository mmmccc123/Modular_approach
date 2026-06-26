import os
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from .cosmos_client import load_settings
from . import perception_pipeline
from .perception_pipeline import (
    DepthMap,
    _serialize_grid_map,
    bundle_to_json,
    init_perception,
    tick,
    update_intrinsics_from_camera_info,
)


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("perception_node")
        self.settings = load_settings()
        self.bridge = CvBridge()
        map_nav_cfg = self.settings.get("map_nav", {})

        use_sim_time = bool(self.settings.get("use_sim_time", True))
        self.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, use_sim_time)])

        self.left_frame = None
        self.right_frame = None
        self.depth_map = None
        self._last_wait_log = 0.0
        self._debug_save_dir = map_nav_cfg.get("debug_save_dir")
        if self._debug_save_dir:
            os.makedirs(self._debug_save_dir, exist_ok=True)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        image_qos = qos_profile_sensor_data
        odom_qos = QoSProfile( depth=10, reliability=ReliabilityPolicy.BEST_EFFORT, )

        self.create_subscription(
            Image,
            self.settings.get("ignition_zed_camera_topic", "/zed/image_rect_color"),
            self.right_callback,
            image_qos,
        )
        self.create_subscription(
            Image,
            self.settings.get("ignition_zed_depth_topic", "/zed/depth_registered"),
            self.depth_callback,
            image_qos,
        )
        self.create_subscription(
            CameraInfo,
            self.settings.get("camera_info_topic", "/zed/camera_info"),
            self.camera_info_callback,
            image_qos,
        )

        if self.settings.get("zed_left_topic"):
            self.create_subscription(
                Image,
                self.settings.get("zed_left_topic"),
                self.left_callback,
                image_qos,
            )
        if self.settings.get("zed_right_topic"):
            self.create_subscription(
                Image,
                self.settings.get("zed_right_topic"),
                self.right_callback,
                image_qos,
            )

        if self.settings.get("pose_mode", self.settings.get("slam_mode", "stub")) == "odom":
            self.create_subscription(
                Odometry,
                self.settings.get("odom_topic", "/odom"),
                self.odom_callback,
                odom_qos,
            )

        self.output_pub = self.create_publisher(
            String,
            self.settings.get("output_topic", "/perception/output"),
            10,
        )
        self.grid_viz_pub = self.create_publisher(
            Image,
            map_nav_cfg.get("viz_topic", "/perception/grid_map/viz"),
            10,
        )
        self.grid_obstacle_pub = self.create_publisher(
            Image,
            map_nav_cfg.get("obstacle_topic", "/perception/grid_map/obstacle"),
            10,
        )
        self.grid_explored_pub = self.create_publisher(
            Image,
            map_nav_cfg.get("explored_topic", "/perception/grid_map/explored"),
            10,
        )
        self.grid_occ_pub = self.create_publisher(
            OccupancyGrid,
            map_nav_cfg.get("occupancy_topic", "/perception/grid_map/occupancy"),
            10,
        )
        self.grid_sem_pub = self.create_publisher(
            Image,
            map_nav_cfg.get("semantic_map_topic", "/perception/grid_map/semantic"),
            10,
        )
        self.grid_sem_labeled_pub = self.create_publisher(
            Image,
            map_nav_cfg.get("semantic_labeled_topic", "/perception/grid_map/semantic_labeled"),
            10,
        )

        rate_hz = self.settings.get("tick_rate_hz", 5.0)
        self.create_timer(1.0 / rate_hz, self.tick_callback)

        self.get_logger().info(
            f"Perception ready | use_sim_time={use_sim_time} | pose_mode="
            f"{self.settings.get('pose_mode', self.settings.get('slam_mode', 'stub'))} "
            f"| grid_frame={map_nav_cfg.get('frame_id', 'odom')} "
            f"| viz={map_nav_cfg.get('viz_topic', '/perception/grid_map/viz')}"
        )

    def left_callback(self, msg: Image):
        self.left_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def right_callback(self, msg: Image):
        self.right_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def depth_callback(self, msg: Image):
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
        self.depth_map = DepthMap(depth)

    def camera_info_callback(self, msg: CameraInfo):
        update_intrinsics_from_camera_info(msg)

    def odom_callback(self, msg: Odometry):
        from .slam_tracker import quaternion_to_yaw

        pos = msg.pose.pose.position
        yaw = quaternion_to_yaw(msg.pose.pose.orientation)
        if perception_pipeline.slam_tracker is not None:
            perception_pipeline.slam_tracker.set_odom(pos.x, pos.y, yaw)

    def _publish_grid_map(self, grid_map: dict):
        if grid_map is None:
            return

        stamp = self.get_clock().now().to_msg()
        frame_id = self.settings.get("map_nav", {}).get("frame_id", "odom")

        viz = grid_map.get("viz_bgr")
        if viz is not None:
            msg = self.bridge.cv2_to_imgmsg(viz, encoding="bgr8")
            msg.header.stamp = stamp
            msg.header.frame_id = frame_id
            self.grid_viz_pub.publish(msg)

        obstacle = grid_map.get("obstacle_u8")
        if obstacle is not None:
            msg = self.bridge.cv2_to_imgmsg(obstacle, encoding="mono8")
            msg.header.stamp = stamp
            msg.header.frame_id = frame_id
            self.grid_obstacle_pub.publish(msg)

        explored = grid_map.get("explored_u8")
        if explored is not None:
            msg = self.bridge.cv2_to_imgmsg(explored, encoding="mono8")
            msg.header.stamp = stamp
            msg.header.frame_id = frame_id
            self.grid_explored_pub.publish(msg)

        occ_data = grid_map.get("occupancy_data")
        map_size = grid_map.get("map_size")
        res_cm = grid_map.get("resolution_cm", 5)
        if occ_data is not None and map_size is not None:
            h, w = map_size
            res_m = res_cm / 100.0
            occ = OccupancyGrid()
            occ.header.stamp = stamp
            occ.header.frame_id = frame_id
            occ.info.resolution = res_m
            occ.info.width = w
            occ.info.height = h
            occ.info.origin.position.x = -(w * res_m) / 2.0
            occ.info.origin.position.y = -(h * res_m) / 2.0
            occ.info.origin.position.z = 0.0
            occ.info.origin.orientation.w = 1.0
            occ.data = occ_data
            self.grid_occ_pub.publish(occ)

        sem_map = grid_map.get("sem_map_bgr")
        if sem_map is not None:
            msg = self.bridge.cv2_to_imgmsg(sem_map, encoding="bgr8")
            msg.header.stamp = stamp
            msg.header.frame_id = frame_id
            self.grid_sem_pub.publish(msg)

        labeled = grid_map.get("labeled_sem_map_bgr")
        if labeled is not None:
            msg = self.bridge.cv2_to_imgmsg(labeled, encoding="bgr8")
            msg.header.stamp = stamp
            msg.header.frame_id = frame_id
            self.grid_sem_labeled_pub.publish(msg)

        if self._debug_save_dir and viz is not None:
            path = os.path.join(self._debug_save_dir, "grid_map_latest.png")
            cv2.imwrite(path, viz)
        if self._debug_save_dir and sem_map is not None:
            cv2.imwrite(
                os.path.join(self._debug_save_dir, "sem_map_latest.png"),
                sem_map,
            )
        if self._debug_save_dir and labeled is not None:
            cv2.imwrite(
                os.path.join(self._debug_save_dir, "sem_map_labeled_latest.png"),
                labeled,
            )

    def tick_callback(self):

        # get one image from left or right in simulation
        rgb = self.right_frame if self.right_frame is not None else self.left_frame
        left_frame = self.left_frame if self.left_frame is not None else rgb
        right_frame = self.right_frame if self.right_frame is not None else rgb
        
        #error case
        if rgb is None or self.depth_map is None:
            now = time.time()
            if now - self._last_wait_log >= 5.0:
                missing = []
                if rgb is None:
                    missing.append("rgb")
                if self.depth_map is None:
                    missing.append("depth")
                self.get_logger().info(f"Waiting for sensors: {', '.join(missing)}")
                self._last_wait_log = now
            return


        # process all of the perception info to mapping and deteciton and segmentation
        bundle = tick(left_frame, right_frame, self.depth_map, self.tf_buffer)


        # !!!!!!!!!! publish output !!!!!!!!!!
        out_msg = String()
        out_msg.data = bundle_to_json(bundle)
        self.output_pub.publish(out_msg)
        self._publish_grid_map(bundle.get("grid_map"))


        # this things is just for logging
        grid = _serialize_grid_map(bundle.get("grid_map")) # just wrapper 
        self.get_logger().info( f"tick | objects={(bundle['object_map'])} | " f"robot={bundle.get('robot_pos')} | grid={grid}" )


def main(args=None):
    init_perception()
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
