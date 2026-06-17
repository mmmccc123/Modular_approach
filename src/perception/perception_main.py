import time

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .cosmos_client import load_settings
from .depth_utils import DepthMap
from .perception_pipeline import (
    _serialize_cosmos,
    bundle_to_json,
    init_perception,
    slam_tracker,
    tick,
)


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("perception_node")
        self.settings = load_settings()
        self.bridge = CvBridge()

        self.left_frame = None
        self.right_frame = None
        self.depth_map = None
        self.pending_instruction = self.settings.get("navigation_instruction")
        self.instruction_loaded = False

        self.create_subscription(
            Image,
            self.settings.get("zed_left_topic", "/zed/zed_node/left/image_rect_color"),
            self.left_callback,
            5,
        )
        self.create_subscription(
            Image,
            self.settings.get("zed_right_topic", "/zed/zed_node/right/image_rect_color"),
            self.right_callback,
            5,
        )
        self.create_subscription(
            Image,
            self.settings.get("zed_depth_topic", "/zed/zed_node/depth/depth_registered"),
            self.depth_callback,
            5,
        )
        self.create_subscription(
            String,
            self.settings.get("instruction_topic", "/perception/instruction"),
            self.instruction_callback,
            5,
        )
        self.output_pub = self.create_publisher(
            String,
            self.settings.get("output_topic", "/perception/output"),
            10,
        )

        rate_hz = self.settings.get("tick_rate_hz", 5.0)
        self.create_timer(1.0 / rate_hz, self.tick_callback)

        self.get_logger().info(
            f"Perception node ready | cosmos_mode={self.settings.get('cosmos_mode')} "
            f"| slam_mode={self.settings.get('slam_mode', 'stub')}"
        )

    def instruction_callback(self, msg: String):
        self.pending_instruction = msg.data
        self.instruction_loaded = False
        self.get_logger().info(f"New instruction: {msg.data}")

    def left_callback(self, msg: Image):
        self.left_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def right_callback(self, msg: Image):
        self.right_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def depth_callback(self, msg: Image):
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
        self.depth_map = DepthMap(depth)

    def tick_callback(self):
        if self.left_frame is None or self.right_frame is None or self.depth_map is None:
            return

        # get linear transfomr from obg SLAM
        twc = slam_tracker.process(self.left_frame, self.right_frame, time.time())

        instruction = None
        if self.pending_instruction and not self.instruction_loaded:
            instruction = self.pending_instruction
            self.instruction_loaded = True

        # get object map from YOLO
        bundle = tick(
            self.left_frame,
            self.right_frame,
            self.depth_map,
            twc,
            instruction=instruction,
        )

        out_msg = String()
        out_msg.data = bundle_to_json(bundle)
        self.output_pub.publish(out_msg)

        self.get_logger().info(
            f"tick | objects={len(bundle['object_map'])} | "
            f"task={bundle['task_status'].get('current')} | "
            f"cosmos={_serialize_cosmos(bundle.get('cosmos_result'))}"
        )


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
        rclpy.shutdown()


if __name__ == "__main__":
    main()
