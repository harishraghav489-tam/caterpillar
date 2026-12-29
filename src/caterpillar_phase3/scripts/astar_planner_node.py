#!/usr/bin/env python3
"""Heading-aware 32-bin A* + collision-checked path smoother with versioning."""

import json
import math
import os
import time
from typing import List, Optional, Tuple

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
import tf2_ros

from caterpillar_phase3.arena_generator import load_arena_config
from caterpillar_phase3.costmap_astar import (
    CostmapConfig,
    GridMap,
    Waypoint3D,
    heading_aware_astar,
    is_path_safe,
)
from caterpillar_phase3.nav_controller import smooth_and_resample_path


def yaw_from_q(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def q_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def grid_from_msg(msg: OccupancyGrid) -> GridMap:
    return GridMap(
        msg.info.width, msg.info.height, msg.info.resolution,
        msg.info.origin.position.x, msg.info.origin.position.y, list(msg.data),
    )


class AStarPlannerNode(Node):
    """Plans 32-bin A* routes, smooths at 0.05 m, and publishes versioned paths."""

    def __init__(self) -> None:
        super().__init__('astar_planner_node')

        default_arena = os.path.join(
            get_package_share_directory('caterpillar_phase3'), 'config', 'arena.yaml'
        )
        self.declare_parameter('arena_yaml', default_arena)
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('odom_topic', '/odometry/filtered')

        arena_cfg = load_arena_config(str(self.get_parameter('arena_yaml').value))
        self.frame_id = str(self.get_parameter('frame_id').value)
        odom_topic = str(self.get_parameter('odom_topic').value)

        ar, rb = arena_cfg['arena'], arena_cfg['robot']
        uncert = float(rb['localization_uncertainty']) + float(rb['detection_uncertainty']) + float(rb['tracking_error'])
        self.cfg = CostmapConfig(
            origin_x=float(ar['grid_origin_x']), origin_y=float(ar['grid_origin_y']),
            arena_length_m=float(ar['length']), arena_width_m=float(ar['width']),
            resolution_m=float(ar['resolution']),
            robot_length_m=float(rb['length']), robot_width_m=float(rb['width']),
            front_overhang_m=float(rb['front_overhang']), rear_overhang_m=float(rb['rear_overhang']),
            left_extent_m=float(rb['left_extent']), right_extent_m=float(rb['right_extent']),
            safety_clearance_m=float(rb['safety_margin']),
            localization_detection_error_m=uncert,
            wall_clearance_m=float(rb['wall_clearance']),
            heading_bins=int(rb['heading_bins']),
        )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.raw_grid: Optional[GridMap] = None
        self.nav_grid: Optional[GridMap] = None
        self.current_pose: Optional[Tuple[float, float, float]] = None
        self.current_goal: Optional[Tuple[float, float, float]] = None
        self.active_smoothed: Optional[List[Waypoint3D]] = None
        self.used_inflation = True
        self.path_version = 0
        self.replan_count = 0
        self.last_plan_wall = 0.0

        self.raw_path_pub = self.create_publisher(Path, '/raw_path', 10)
        self.smoothed_pub = self.create_publisher(Path, '/smoothed_path', 10)
        self.planned_pub = self.create_publisher(Path, '/planned_path', 10)
        self.prev_path_pub = self.create_publisher(Path, '/previous_path', 10)
        self.meta_pub = self.create_publisher(String, '/planned_directions', 10)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.raw_sub = self.create_subscription(OccupancyGrid, '/raw_costmap', self._raw_cb, latched)
        self.nav_sub = self.create_subscription(OccupancyGrid, '/navigation_costmap', self._nav_cb, latched)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self._odom_cb, 10)
        self.goal_sub = self.create_subscription(PoseStamped, '/mission_goal', self._goal_cb, 10)
        self.replan_sub = self.create_subscription(String, '/replan_request', self._replan_cb, 10)
        self.get_logger().info('[PLANNER] Heading-aware 32-bin AStarPlannerNode + smoother ready.')

    def _update_pose(self, odom_msg: Odometry) -> None:
        p, q = odom_msg.pose.pose.position, odom_msg.pose.pose.orientation
        oyaw = yaw_from_q(q.x, q.y, q.z, q.w)
        try:
            tf = self.tf_buffer.lookup_transform(self.frame_id, odom_msg.header.frame_id or 'odom', rclpy.time.Time())
            tx, ty = tf.transform.translation.x, tf.transform.translation.y
            tq = tf.transform.rotation
            tyaw = yaw_from_q(tq.x, tq.y, tq.z, tq.w)
            mx = tx + p.x * math.cos(tyaw) - p.y * math.sin(tyaw)
            my = ty + p.x * math.sin(tyaw) + p.y * math.cos(tyaw)
            self.current_pose = (mx, my, math.atan2(math.sin(tyaw + oyaw), math.cos(tyaw + oyaw)))
        except Exception:
            self.current_pose = (p.x + 1.0, p.y - 1.0, oyaw)

    def _odom_cb(self, msg: Odometry) -> None:
        self._update_pose(msg)
        if self.current_goal is None:
            return
        if self.active_smoothed is None:
            if (time.monotonic() - self.last_plan_wall) >= 1.0:
                self._plan(is_replan=False)
            return
        # Replan if robot deviates > 0.75 m from active smoothed path
        rx, ry, _ = self.current_pose
        min_d = min(math.hypot(w.x - rx, w.y - ry) for w in self.active_smoothed)
        if min_d > 0.75 and (time.monotonic() - self.last_plan_wall) > 1.2:
            self.get_logger().warn(f'[PLANNER] Robot deviated {min_d:.2f}m from route; replanning.')
            self._plan(is_replan=True)

    def _raw_cb(self, msg: OccupancyGrid) -> None:
        self.raw_grid = grid_from_msg(msg)

    def _nav_cb(self, msg: OccupancyGrid) -> None:
        self.nav_grid = grid_from_msg(msg)
        if self.current_goal is None or self.current_pose is None:
            return
        if self.active_smoothed is None:
            if (time.monotonic() - self.last_plan_wall) >= 1.0:
                self._plan(is_replan=False)
            return
        check_g = self.nav_grid if self.used_inflation or self.raw_grid is None else self.raw_grid
        if not is_path_safe(check_g, [(w.x, w.y) for w in self.active_smoothed], self.cfg):
            self.get_logger().warn('[PLANNER] Existing path blocked | Searching alternative route')
            self._plan(is_replan=True)

    def _goal_cb(self, msg: PoseStamped) -> None:
        q = msg.pose.orientation
        new_goal = (msg.pose.position.x, msg.pose.position.y, yaw_from_q(q.x, q.y, q.z, q.w))
        if self.current_goal == new_goal and self.active_smoothed is not None:
            return
        self.current_goal = new_goal
        self._plan(is_replan=False)

    def _replan_cb(self, _msg: String) -> None:
        if (time.monotonic() - self.last_plan_wall) < 1.0:
            return
        self.get_logger().warn('[PLANNER] Controller requested replan | Searching alternative route')
        self._plan(is_replan=True)

    def _to_path_msg(self, route: List[Waypoint3D], stamp) -> Path:
        msg = Path()
        msg.header.frame_id, msg.header.stamp = self.frame_id, stamp
        for w in route:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = w.x, w.y
            qx, qy, qz, qw = q_from_yaw(w.yaw)
            ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = qx, qy, qz, qw
            msg.poses.append(ps)
        return msg

    def _plan(self, is_replan: bool) -> None:
        if self.nav_grid is None or self.current_pose is None or self.current_goal is None:
            return

        t0 = time.monotonic()
        self.last_plan_wall = t0
        stamp = self.get_clock().now().to_msg()
        if is_replan and self.active_smoothed:
            self.prev_path_pub.publish(self._to_path_msg(self.active_smoothed, stamp))
            self.replan_count += 1

        raw_route = heading_aware_astar(self.nav_grid, self.current_pose, self.current_goal, self.cfg)
        active_g = self.nav_grid
        self.used_inflation = True
        if raw_route is None and self.raw_grid is not None:
            raw_route = heading_aware_astar(self.raw_grid, self.current_pose, self.current_goal, self.cfg)
            active_g = self.raw_grid
            self.used_inflation = False

        self.path_version += 1
        if raw_route is None:
            self.active_smoothed = None
            empty = self._to_path_msg([], stamp)
            self.raw_path_pub.publish(empty)
            self.smoothed_pub.publish(empty)
            self.planned_pub.publish(empty)
            meta = String()
            meta.data = json.dumps({'version': self.path_version, 'directions': [], 'plan_ms': 0.0, 'replans': self.replan_count})
            self.meta_pub.publish(meta)
            self.get_logger().error('[PLANNER] No safe path available')
            return

        smoothed = smooth_and_resample_path(raw_route, active_g, self.cfg, sample_spacing=0.05)
        self.active_smoothed = smoothed
        dt_ms = (time.monotonic() - t0) * 1000.0

        self.raw_path_pub.publish(self._to_path_msg(raw_route, stamp))
        sm_msg = self._to_path_msg(smoothed, stamp)
        self.smoothed_pub.publish(sm_msg)
        self.planned_pub.publish(sm_msg)

        meta = String()
        meta.data = json.dumps({
            'version': self.path_version,
            'directions': [w.direction for w in smoothed],
            'plan_ms': round(dt_ms, 1),
            'replans': self.replan_count,
        })
        self.meta_pub.publish(meta)

        mid = smoothed[len(smoothed) // 2]
        side = 'Left' if mid.y > self.current_pose[1] else 'Right'
        self.get_logger().info(
            f'[PLANNER] {side} avoidance route selected | New path generated ({len(smoothed)} pts, {dt_ms:.1f} ms, v={self.path_version})'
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
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
