import time

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .cosmos_client import load_settings
from .depth_utils import DepthMap
from .image_utils import ros_image_to_bgr, ros_image_to_depth, to_bgr_numpy
from . import perception_pipeline
from .perception_pipeline import (
    _serialize_cosmos,
    bundle_to_json,
    init_perception,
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
            self.settings.get(
                "zed_left_topic", "/zed/zed_node/left/color/rect/image"
            ),
            self.left_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            self.settings.get(
                "zed_right_topic", "/zed/zed_node/right/color/rect/image"
            ),
            self.right_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image,
            self.settings.get(
                "zed_depth_topic", "/zed/zed_node/depth/depth_registered"
            ),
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

    def _image_msg_to_bgr(self, msg: Image):
        """Decode ZED images without cv_bridge color conversion (broken on Jetson)."""
        bgr = ros_image_to_bgr(msg)
        if bgr is not None:
            return bgr

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            return to_bgr_numpy(frame)
        except Exception as exc:
            self.get_logger().warning(
                f"Failed to decode image encoding={msg.encoding}: {exc}"
            )
            return None

    def instruction_callback(self, msg: String):
        self.pending_instruction = msg.data
        self.instruction_loaded = False
        self.get_logger().info(f"New instruction: {msg.data}")

    def left_callback(self, msg: Image):
        frame = self._image_msg_to_bgr(msg)
        if frame is not None:
            self.left_frame = frame

    def right_callback(self, msg: Image):
        frame = self._image_msg_to_bgr(msg)
        if frame is not None:
            self.right_frame = frame

    def depth_callback(self, msg: Image):
        depth = ros_image_to_depth(msg)
        if depth is None:
            try:
                depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
            except Exception as exc:
                self.get_logger().warning(
                    f"Failed to decode depth encoding={msg.encoding}: {exc}"
                )
                return
        self.depth_map = DepthMap(depth)

    def tick_callback(self):
        if self.left_frame is None or self.right_frame is None or self.depth_map is None:
            return

        # this is from orb SLAM getting linear transform
        twc = perception_pipeline.slam_tracker.process( self.left_frame, self.right_frame, time.time() )

        instruction = None
        if self.pending_instruction and not self.instruction_loaded:
            instruction = self.pending_instruction
            self.instruction_loaded = True

        # using all of the infomration, from YOLO, it gets all the data
        # robot_pos" 
        # object_map         from detection
        # scene_graph        just topological graph
        # free_mask          from segmentation
        # semantic_map       getting nearest_obj object
        # current_task       from LLM
        # task_status        from LLM
        bundle = tick(
            self.left_frame,
            self.right_frame,
            self.depth_map,
            twc,
            instruction=instruction, )

        out_msg = String()
        out_msg.data = bundle_to_json(bundle)
        self.output_pub.publish(out_msg)

        self.get_logger().info(
            f"tick | objects={len(bundle['object_map'])} | "
            f"what is seeing now {bundle['object_map']}"
            f"task={bundle['task_status'].get('current')} | "
            f"semactic map {bundle['semantic_map'].nearest_obj('brick' ,  bundle['robot_pos'])} | "
            f"free mask  {bundle['free_mask']} | "
            f"current task = {bundle['current_task']} "
            # f"cosmos={_serialize_cosmos(bundle.get('cosmos_result'))}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        init_perception()
    except Exception:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        raise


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
