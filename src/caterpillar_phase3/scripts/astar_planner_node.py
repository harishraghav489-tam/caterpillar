#!/usr/bin/env python3
"""A* path planner node for Phase 3 Caterpillar simulation."""

from typing import List, Optional, Tuple

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from caterpillar_phase3.costmap_astar import GridMap, astar_plan_two_tier, is_path_safe


def grid_from_msg(msg: OccupancyGrid) -> GridMap:
    """Convert nav_msgs/OccupancyGrid into a GridMap."""
    return GridMap(
        width_cells=msg.info.width,
        height_cells=msg.info.height,
        resolution=msg.info.resolution,
        origin_x=msg.info.origin.position.x,
        origin_y=msg.info.origin.position.y,
        data=list(msg.data),
    )


class AStarPlannerNode(Node):
    """Plans and replans collision-free A* paths on /costmap/inflated."""

    def __init__(self) -> None:
        super().__init__('astar_planner_node')

        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('original_costmap_topic', '/costmap/original')
        self.declare_parameter('inflated_costmap_topic', '/costmap/inflated')
        self.declare_parameter('odom_topic', '/odometry/filtered')
        self.declare_parameter('planned_path_topic', '/planned_path')
        self.declare_parameter('replanned_path_topic', '/replanned_path')

        self.frame_id = str(self.get_parameter('frame_id').value)
        orig_topic = str(self.get_parameter('original_costmap_topic').value)
        costmap_topic = str(self.get_parameter('inflated_costmap_topic').value)
        odom_topic = str(self.get_parameter('odom_topic').value)
        planned_topic = str(self.get_parameter('planned_path_topic').value)
        replanned_topic = str(self.get_parameter('replanned_path_topic').value)

        self.orig_grid: Optional[GridMap] = None
        self.grid: Optional[GridMap] = None
        self.used_inflation = True
        self.current_xy: Optional[Tuple[float, float]] = None
        self.current_goal: Optional[Tuple[float, float]] = None
        self.active_path: Optional[List[Tuple[float, float]]] = None

        self.planned_pub = self.create_publisher(Path, planned_topic, 10)
        self.replanned_pub = self.create_publisher(Path, replanned_topic, 10)

        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.orig_sub = self.create_subscription(
            OccupancyGrid, orig_topic, self._orig_costmap_callback, latched_qos
        )
        self.costmap_sub = self.create_subscription(
            OccupancyGrid, costmap_topic, self._costmap_callback, latched_qos
        )
        self.odom_sub = self.create_subscription(
            Odometry, odom_topic, self._odom_callback, 10
        )
        self.goal_sub = self.create_subscription(
            PoseStamped, '/mission_goal', self._goal_callback, 10
        )

        self.get_logger().info('AStarPlannerNode initialized.')

    def _to_path_msg(self, pts: List[Tuple[float, float]]) -> Path:
        msg = Path()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in pts:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = x
            ps.pose.position.y = y
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        return msg

    def _odom_callback(self, msg: Odometry) -> None:
        self.current_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        if self.current_goal is not None and self.active_path is None:
            self._plan(is_replan=False)

    def _goal_callback(self, msg: PoseStamped) -> None:
        new_goal = (msg.pose.position.x, msg.pose.position.y)
        if self.current_goal == new_goal and self.active_path is not None:
            return
        self.current_goal = new_goal
        self._plan(is_replan=False)

    def _orig_costmap_callback(self, msg: OccupancyGrid) -> None:
        self.orig_grid = grid_from_msg(msg)

    def _costmap_callback(self, msg: OccupancyGrid) -> None:
        self.grid = grid_from_msg(msg)
        if self.current_goal is None or self.current_xy is None:
            return

        active_grid = self.grid if self.used_inflation or self.orig_grid is None else self.orig_grid
        if self.active_path is None:
            self._plan(is_replan=False)
        elif not is_path_safe(active_grid, self.active_path):
            self.get_logger().warn(
                'Current A* path is blocked by updated costmap! Replanning...'
            )
            self._plan(is_replan=True)

    def _plan(self, is_replan: bool) -> None:
        if self.grid is None or self.current_xy is None or self.current_goal is None:
            return

        orig = self.orig_grid if self.orig_grid is not None else self.grid
        pts, used_inf = astar_plan_two_tier(orig, self.grid, self.current_xy, self.current_goal)
        self.used_inflation = used_inf
        if pts is None:
            self.active_path = None
            empty = self._to_path_msg([])
            if is_replan:
                self.replanned_pub.publish(empty)
            else:
                self.planned_pub.publish(empty)
            self.get_logger().error(
                f'No safe A* path available from {self.current_xy} to {self.current_goal}!'
            )
            return

        mode_label = 'inflated costmap' if used_inf else 'uninflated complex-area fallback'
        self.active_path = pts
        path_msg = self._to_path_msg(pts)
        if is_replan:
            self.replanned_pub.publish(path_msg)
            self.get_logger().info(
                f'Published updated A* path ({len(pts)} waypoints, {mode_label}) after replanning.'
            )
        else:
            self.planned_pub.publish(path_msg)
            self.get_logger().info(
                f'Published initial A* path ({len(pts)} waypoints, {mode_label}) to {self.current_goal}.'
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AStarPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
