import json

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import String

from .behavior_planning import behavior_planer
from .mission_planning import task_planner
from .motion_planning import DWAPlanner, GridAStar


class _TaskView:
    def __init__(self, data):
        self.action = data.get("action", "unknown")
        self.target = data.get("target", {})
        self.constraints = data.get("constraints", [])
        self.status = data.get("status", "active")


class _TaskMemoryView:
    def __init__(self, current_task_data):
        self.current = _TaskView(current_task_data) if current_task_data else None


class PlanNode(Node):
    def __init__(self):
        super().__init__("planning_node")

        self.robot_pos = None
        self.object_map = {}
        self.scene_graph = None
        self.current_task = None
        self.has_perception = False

        self.task_planner = task_planner(None, None)
        self.behavior_planner = behavior_planer()
        self.global_planner = GridAStar()
        self.local_planner = DWAPlanner()

        self.create_subscription( String, "/perception/output", self.plan_callback, 10,)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        rate_hz = 3.0
        self.create_timer(1.0 / rate_hz, self.tick_callback)
        self.get_logger().info("Planning node ready")

    def plan_callback(self, msg: String):
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warn("Invalid perception JSON")
            return

        self.robot_pos = data.get("robot_pos")
        self.robot_yaw = data.get("robot_yaw")
        raw_map = data.get("object_map") or {}
        self.object_map = {int(k): v for k, v in raw_map.items()}
        self.scene_graph = data.get("scene_graph")
        self.current_task = data.get("current_task")
        self.has_perception = self.robot_pos is not None

    def tick_callback(self):
        if not self.has_perception or self.robot_pos is None:
            return

        task_memory = _TaskMemoryView(self.current_task)
        # self.get_logger().info(f"task memory: {task_memory.current}")

        # get which object we should go 
        current_goal = self.task_planner.get_current_goal( task_memory, self.object_map, self.robot_pos )

        if current_goal is None:
            return

        if current_goal.get("status") != "ready":
            self.get_logger().info( f"current task memory : {task_memory.current.target}" )
            self.get_logger().info( f"goal status={current_goal.get('status')} task={current_goal.get('task')}" )
            return

        # FSM based on surrounding object
        behavior, _ = self.behavior_planner.decide(
            self.robot_pos,
            self.object_map, 
            current_goal.get("constraints", []),
        )

        obstacles = [ (obj["world_pos"][0], obj["world_pos"][2]) for key,obj in self.object_map.items() if key != current_goal["goal_track_id"] ]
        robot_state = (self.robot_pos[0], self.robot_pos[2], self.robot_yaw)
        goal_pos = (current_goal["goal_pos"][0], current_goal["goal_pos"][2])

        # DETERMINE velocity integrating all information
        # self.get_logger().info(f"obstacle {obstacles}")
        # self.get_logger().info(f"goal {goal_pos}")
        v_vel, w_vel = self.local_planner.plan( robot_state, goal_pos, obstacles, behavior, )

        twist = Twist()
        twist.linear.x = float(v_vel)
        twist.angular.z = float(w_vel)
        self.cmd_pub.publish(twist)

        self.get_logger().info(
            f"behavior={behavior.name} | v={v_vel:.2f} w={w_vel:.2f}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = PlanNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
