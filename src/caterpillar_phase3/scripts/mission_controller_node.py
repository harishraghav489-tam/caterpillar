#!/usr/bin/env python3
"""Mission state machine and path-following controller for Phase 3."""

from enum import Enum
import math
from typing import List, Optional, Tuple

from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from caterpillar_phase3.costmap_astar import GridMap, is_path_safe


class MissionState(Enum):
    """Required Phase 3 mission states."""

    PLAN_TO_EXCAVATION = 'PLAN_TO_EXCAVATION'
    MOVE_TO_EXCAVATION = 'MOVE_TO_EXCAVATION'
    EXCAVATING = 'EXCAVATING'
    PLAN_TO_CONSTRUCTION = 'PLAN_TO_CONSTRUCTION'
    MOVE_TO_CONSTRUCTION = 'MOVE_TO_CONSTRUCTION'
    DUMPING = 'DUMPING'
    COMPLETE = 'COMPLETE'
    STOPPED = 'STOPPED'


def normalize_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """Extract planar yaw (rad) from a quaternion."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def clamp(value: float, limit: float) -> float:
    """Clamp value symmetrically to [-limit, limit]."""
    return max(-limit, min(limit, value))


class MissionControllerNode(Node):
    """Coordinates A* planning, path following, localization watchdog, and timed tasks."""

    def __init__(self) -> None:
        super().__init__('mission_controller_node')

        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('odom_topic', '/odometry/filtered')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('original_costmap_topic', '/costmap/original')
        self.declare_parameter('inflated_costmap_topic', '/costmap/inflated')
        self.declare_parameter('mission_state_topic', '/mission_state')

        self.declare_parameter('localization_timeout_sec', 0.75)
        self.declare_parameter('start_x', 0.0)
        self.declare_parameter('start_y', 0.0)
        self.declare_parameter('start_yaw', 0.0)

        self.declare_parameter('robot_half_length_m', 0.60)
        self.declare_parameter('bucket_reach_m', 0.60)
        self.declare_parameter('excavation_parts', ['5.3,0.7', '5.3,1.2', '5.3,1.7', '5.7,0.7', '5.7,1.6'])
        self.declare_parameter('excavation_target_x', 5.7)
        self.declare_parameter('excavation_target_y', 1.3)
        self.declare_parameter('construction_target_x', 5.7)
        self.declare_parameter('construction_target_y', -1.3)
        self.declare_parameter('dump_target_yaw', 0.0)
        self.declare_parameter('dump_reach_m', 0.60)
        self.declare_parameter('heading_tolerance_rad', 0.08)

        self.declare_parameter('excavation_duration_sec', 3.0)
        self.declare_parameter('dumping_duration_sec', 3.0)
        self.declare_parameter('excavation_cmd_topic', '/esp32/excavation_cmd')
        self.declare_parameter('excavation_status_topic', '/esp32/excavation_status')
        self.declare_parameter('dumping_cmd_topic', '/esp32/dumping_cmd')
        self.declare_parameter('dumping_status_topic', '/esp32/dumping_status')
        self.declare_parameter('simulate_esp32_handshake', True)
        self.declare_parameter('loop_mission', True)

        self.declare_parameter('waypoint_tolerance_m', 0.18)
        self.declare_parameter('goal_tolerance_m', 0.15)
        self.declare_parameter('max_linear_speed', 0.40)
        self.declare_parameter('max_angular_speed', 0.80)
        self.declare_parameter('kp_linear', 0.85)
        self.declare_parameter('kp_angular', 1.60)
        self.declare_parameter('control_rate_hz', 20.0)

        self.frame_id = str(self.get_parameter('frame_id').value)
        odom_topic = str(self.get_parameter('odom_topic').value)
        cmd_topic = str(self.get_parameter('cmd_vel_topic').value)
        orig_costmap_topic = str(self.get_parameter('original_costmap_topic').value)
        costmap_topic = str(self.get_parameter('inflated_costmap_topic').value)
        state_topic = str(self.get_parameter('mission_state_topic').value)

        self.loc_timeout = float(self.get_parameter('localization_timeout_sec').value)
        self.start_xy = (
            float(self.get_parameter('start_x').value),
            float(self.get_parameter('start_y').value),
        )
        half_len = float(self.get_parameter('robot_half_length_m').value)
        front_reach = half_len + float(self.get_parameter('bucket_reach_m').value)
        dump_reach = half_len + float(self.get_parameter('dump_reach_m').value)
        self.dump_yaw = float(self.get_parameter('dump_target_yaw').value)
        self.heading_tol = float(self.get_parameter('heading_tolerance_rad').value)

        self.con_target = (
            float(self.get_parameter('construction_target_x').value),
            float(self.get_parameter('construction_target_y').value),
        )
        self.con_approach = (
            self.con_target[0] - dump_reach * math.cos(self.dump_yaw),
            self.con_target[1] - dump_reach * math.sin(self.dump_yaw),
        )

        # Parse 5 excavation parts and sort by shortest distance from construction dump spot
        raw_parts = [
            s.strip() for s in self.get_parameter('excavation_parts').value if s.strip()
        ]
        parsed_parts = []
        for s in raw_parts:
            px, py = (float(v.strip()) for v in s.split(','))
            parsed_parts.append((px, py))
        if not parsed_parts:
            parsed_parts = [(
                float(self.get_parameter('excavation_target_x').value),
                float(self.get_parameter('excavation_target_y').value),
            )]
        parsed_parts.sort(
            key=lambda pt: math.hypot(pt[0] - self.con_target[0], pt[1] - self.con_target[1])
        )
        self.exc_parts = parsed_parts
        self.exc_approaches = [(px - front_reach, py) for px, py in parsed_parts]
        self.exc_part_idx = 0
        self.exc_target = self.exc_parts[0]
        self.exc_approach = self.exc_approaches[0]
        self.aligning_at_dump = False

        self.exc_duration = float(self.get_parameter('excavation_duration_sec').value)
        self.dump_duration = float(self.get_parameter('dumping_duration_sec').value)
        exc_cmd_topic = str(self.get_parameter('excavation_cmd_topic').value)
        exc_status_topic = str(self.get_parameter('excavation_status_topic').value)
        dump_cmd_topic = str(self.get_parameter('dumping_cmd_topic').value)
        dump_status_topic = str(self.get_parameter('dumping_status_topic').value)
        self.simulate_esp32 = bool(self.get_parameter('simulate_esp32_handshake').value)
        self.loop_mission = bool(self.get_parameter('loop_mission').value)
        self.wp_tol = float(self.get_parameter('waypoint_tolerance_m').value)
        self.goal_tol = float(self.get_parameter('goal_tolerance_m').value)
        self.max_lin = float(self.get_parameter('max_linear_speed').value)
        self.max_ang = float(self.get_parameter('max_angular_speed').value)
        self.kp_lin = float(self.get_parameter('kp_linear').value)
        self.kp_ang = float(self.get_parameter('kp_angular').value)
        rate_hz = float(self.get_parameter('control_rate_hz').value)

        self.state = MissionState.PLAN_TO_EXCAVATION
        self.pre_stop_state = MissionState.PLAN_TO_EXCAVATION
        self.current_pose: Optional[Tuple[float, float, float]] = None
        self.last_odom_time = None
        self.orig_grid: Optional[GridMap] = None
        self.grid: Optional[GridMap] = None
        self.active_path: List[Tuple[float, float]] = []
        self.path_idx = 0
        self.replan_warned = False
        self.task_start_time = None
        self.last_goal_sent: Optional[Tuple[float, float]] = None
        self.exc_done_received = False
        self.dump_done_received = False
        self.sim_esp32_sent = False

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)
        self.goal_pub = self.create_publisher(PoseStamped, '/mission_goal', 10)
        self.state_pub = self.create_publisher(String, state_topic, 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/goal_markers', 10)
        self.exc_cmd_pub = self.create_publisher(String, exc_cmd_topic, 10)
        self.dump_cmd_pub = self.create_publisher(String, dump_cmd_topic, 10)
        # Simulated ESP32 status publishers (used only when simulate_esp32_handshake is True)
        self.sim_exc_status_pub = self.create_publisher(String, exc_status_topic, 10)
        self.sim_dump_status_pub = self.create_publisher(String, dump_status_topic, 10)

        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self._odom_cb, 10)
        self.exc_status_sub = self.create_subscription(
            String, exc_status_topic, self._exc_status_cb, 10
        )
        self.dump_status_sub = self.create_subscription(
            String, dump_status_topic, self._dump_status_cb, 10
        )
        self.orig_costmap_sub = self.create_subscription(
            OccupancyGrid, orig_costmap_topic, self._orig_costmap_cb, latched_qos
        )
        self.costmap_sub = self.create_subscription(
            OccupancyGrid, costmap_topic, self._costmap_cb, latched_qos
        )
        self.planned_sub = self.create_subscription(
            Path, '/planned_path', self._path_cb, 10
        )
        self.replanned_sub = self.create_subscription(
            Path, '/replanned_path', self._path_cb, 10
        )

        self.timer = self.create_timer(1.0 / rate_hz, self._control_loop)
        self.viz_timer = self.create_timer(1.0, self._publish_goal_markers)

        self.get_logger().info(
            f'MissionController initialized. Excavation approach={self.exc_approach}, '
            f'Construction approach={self.con_approach} (front_reach={front_reach:.2f} m).'
        )

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        o = msg.pose.pose.orientation
        self.current_pose = (p.x, p.y, yaw_from_quaternion(o.x, o.y, o.z, o.w))
        self.last_odom_time = self.get_clock().now()

    def _orig_costmap_cb(self, msg: OccupancyGrid) -> None:
        self.orig_grid = GridMap(
            width_cells=msg.info.width,
            height_cells=msg.info.height,
            resolution=msg.info.resolution,
            origin_x=msg.info.origin.position.x,
            origin_y=msg.info.origin.position.y,
            data=list(msg.data),
        )

    def _costmap_cb(self, msg: OccupancyGrid) -> None:
        self.grid = GridMap(
            width_cells=msg.info.width,
            height_cells=msg.info.height,
            resolution=msg.info.resolution,
            origin_x=msg.info.origin.position.x,
            origin_y=msg.info.origin.position.y,
            data=list(msg.data),
        )

    def _path_cb(self, msg: Path) -> None:
        pts = [(ps.pose.position.x, ps.pose.position.y) for ps in msg.poses]
        if not pts:
            if self.state in (
                MissionState.MOVE_TO_EXCAVATION,
                MissionState.MOVE_TO_CONSTRUCTION,
                MissionState.PLAN_TO_EXCAVATION,
                MissionState.PLAN_TO_CONSTRUCTION,
            ):
                self._stop_robot('No safe A* path available! Robot stopped.')
            return

        expected_goal = None
        if self.state in (MissionState.PLAN_TO_EXCAVATION, MissionState.MOVE_TO_EXCAVATION):
            expected_goal = self.exc_approach
        elif self.state in (MissionState.PLAN_TO_CONSTRUCTION, MissionState.MOVE_TO_CONSTRUCTION):
            expected_goal = self.con_approach
        elif self.state == MissionState.STOPPED and self.last_goal_sent is not None:
            expected_goal = self.last_goal_sent

        if expected_goal is not None:
            end_x, end_y = pts[-1]
            if math.hypot(end_x - expected_goal[0], end_y - expected_goal[1]) > 0.35:
                return

        self.active_path = pts
        self.path_idx = 0
        self.replan_warned = False
        if self.state == MissionState.PLAN_TO_EXCAVATION:
            self.state = MissionState.MOVE_TO_EXCAVATION
        elif self.state == MissionState.PLAN_TO_CONSTRUCTION:
            self.state = MissionState.MOVE_TO_CONSTRUCTION
        elif self.state == MissionState.STOPPED and self.last_goal_sent is not None:
            if self.last_goal_sent == self.exc_approach:
                self.state = MissionState.MOVE_TO_EXCAVATION
            elif self.last_goal_sent == self.con_approach:
                self.state = MissionState.MOVE_TO_CONSTRUCTION

    def _publish_stop(self) -> None:
        self.cmd_pub.publish(Twist())

    def _stop_robot(self, reason: str) -> None:
        self._publish_stop()
        if self.state != MissionState.STOPPED:
            self.pre_stop_state = self.state
            self.get_logger().error(reason)
        self.state = MissionState.STOPPED

    def _send_goal(self, goal_xy: Tuple[float, float]) -> None:
        if self.last_goal_sent == goal_xy:
            return
        msg = PoseStamped()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = goal_xy[0]
        msg.pose.position.y = goal_xy[1]
        msg.pose.orientation.w = 1.0
        self.goal_pub.publish(msg)
        self.last_goal_sent = goal_xy

    def _localization_is_fresh(self) -> bool:
        if self.current_pose is None or self.last_odom_time is None:
            return False
        age = (self.get_clock().now() - self.last_odom_time).nanoseconds / 1e9
        return age <= self.loc_timeout

    def _follow_path(self) -> bool:
        """Follow active_path; return True when final goal is reached."""
        if not self.active_path or self.current_pose is None:
            self._publish_stop()
            return False

        check_grid = self.orig_grid if self.orig_grid is not None else self.grid
        if check_grid is not None and not is_path_safe(
            check_grid, self.active_path[self.path_idx :]
        ):
            self._publish_stop()
            if not self.replan_warned:
                self.get_logger().warn('Current path became unsafe; stopping while replanning.')
                self.replan_warned = True
            return False
        self.replan_warned = False

        x, y, yaw = self.current_pose
        lookahead = max(self.wp_tol, 0.20)
        while self.path_idx < len(self.active_path) - 1:
            wx, wy = self.active_path[self.path_idx]
            if math.hypot(wx - x, wy - y) <= lookahead:
                self.path_idx += 1
            else:
                break

        tx, ty = self.active_path[self.path_idx]
        dist = math.hypot(tx - x, ty - y)
        if self.path_idx == len(self.active_path) - 1 and dist <= self.goal_tol:
            self._publish_stop()
            return True

        desired_yaw = math.atan2(ty - y, tx - x)
        heading_err = normalize_angle(desired_yaw - yaw)

        cmd = Twist()
        cmd.angular.z = clamp(self.kp_ang * heading_err, self.max_ang)
        if abs(heading_err) < 0.70:
            cmd.linear.x = clamp(self.kp_lin * dist, self.max_lin)
        else:
            cmd.linear.x = 0.0
        self.cmd_pub.publish(cmd)
        return False

    def _exc_status_cb(self, msg: String) -> None:
        if msg.data.strip().lower() == 'excavating finished':
            self.exc_done_received = True

    def _dump_status_cb(self, msg: String) -> None:
        if msg.data.strip().lower() == 'dumping finished':
            self.dump_done_received = True

    def run_excavation_placeholder(self) -> bool:
        """Simulated ESP32 excavation timer; publishes 'excavating finished' to Jetson."""
        self._publish_stop()
        if self.simulate_esp32 and not self.sim_esp32_sent:
            elapsed = (self.get_clock().now() - self.task_start_time).nanoseconds / 1e9
            if elapsed >= self.exc_duration:
                done_msg = String()
                done_msg.data = 'excavating finished'
                self.sim_exc_status_pub.publish(done_msg)
                self.sim_esp32_sent = True
        return self.exc_done_received

    def run_dumping_placeholder(self) -> bool:
        """Simulated ESP32 dumping timer; publishes 'dumping finished' to Jetson."""
        self._publish_stop()
        if self.simulate_esp32 and not self.sim_esp32_sent:
            elapsed = (self.get_clock().now() - self.task_start_time).nanoseconds / 1e9
            if elapsed >= self.dump_duration:
                done_msg = String()
                done_msg.data = 'dumping finished'
                self.sim_dump_status_pub.publish(done_msg)
                self.sim_esp32_sent = True
        return self.dump_done_received

    def _control_loop(self) -> None:
        state_msg = String()
        state_msg.data = self.state.value
        self.state_pub.publish(state_msg)

        if self.state == MissionState.COMPLETE:
            self._publish_stop()
            return

        if not self._localization_is_fresh():
            self._stop_robot('Localization data missing or too old! Stopping robot.')
            return

        if self.state == MissionState.STOPPED and self.last_goal_sent is None:
            self.get_logger().info('Localization active. Resuming mission planning.')
            self.state = self.pre_stop_state

        if self.state == MissionState.PLAN_TO_EXCAVATION:
            self._publish_stop()
            self._send_goal(self.exc_approach)
            return

        if self.state == MissionState.MOVE_TO_EXCAVATION:
            if self._follow_path():
                print('Excavation area reached', flush=True)
                self.get_logger().info(
                    f'Excavation area reached (part {self.exc_part_idx + 1}/{len(self.exc_approaches)}: '
                    f'{self.exc_parts[self.exc_part_idx]})'
                )
                cmd_msg = String()
                cmd_msg.data = 'excavating area reached'
                self.exc_cmd_pub.publish(cmd_msg)
                self.exc_done_received = False
                self.sim_esp32_sent = False
                self.task_start_time = self.get_clock().now()
                self.state = MissionState.EXCAVATING
            return

        if self.state == MissionState.EXCAVATING:
            if self.run_excavation_placeholder():
                print('Excavating finished', flush=True)
                self.get_logger().info('Excavating finished')
                self.active_path = []
                self.last_goal_sent = None
                next_idx = self.exc_part_idx + 1
                if next_idx >= len(self.exc_approaches):
                    self.get_logger().info(
                        f'Completed all {len(self.exc_approaches)} excavation parts; restarting from part 1/{len(self.exc_approaches)}.'
                    )
                    next_idx = 0
                self.exc_part_idx = next_idx
                self.exc_target = self.exc_parts[self.exc_part_idx]
                self.exc_approach = self.exc_approaches[self.exc_part_idx]
                self.state = MissionState.PLAN_TO_CONSTRUCTION
            return

        if self.state == MissionState.PLAN_TO_CONSTRUCTION:
            self._publish_stop()
            self.aligning_at_dump = False
            self._send_goal(self.con_approach)
            return

        if self.state == MissionState.MOVE_TO_CONSTRUCTION:
            if not self.aligning_at_dump:
                if self._follow_path():
                    self.aligning_at_dump = True
                    self.get_logger().info(
                        f'Reached dump approach; aligning to {self.dump_yaw:.2f} rad for small dump spot.'
                    )
            else:
                heading_err = normalize_angle(self.dump_yaw - self.current_pose[2])
                if abs(heading_err) <= self.heading_tol:
                    self._publish_stop()
                    self.aligning_at_dump = False
                    print('Construction area reached', flush=True)
                    self.get_logger().info('Construction area reached')
                    cmd_msg = String()
                    cmd_msg.data = 'construction area reached'
                    self.dump_cmd_pub.publish(cmd_msg)
                    self.dump_done_received = False
                    self.sim_esp32_sent = False
                    self.task_start_time = self.get_clock().now()
                    self.state = MissionState.DUMPING
                else:
                    cmd = Twist()
                    cmd.angular.z = clamp(self.kp_ang * heading_err, self.max_ang)
                    self.cmd_pub.publish(cmd)
            return

        if self.state == MissionState.DUMPING:
            if self.run_dumping_placeholder():
                print('Dumping finished', flush=True)
                self.get_logger().info('Dumping finished')
                self.active_path = []
                self.last_goal_sent = None
                if self.loop_mission:
                    self.state = MissionState.PLAN_TO_EXCAVATION
                else:
                    self.state = MissionState.COMPLETE
            return

        if self.state == MissionState.STOPPED:
            self._publish_stop()

    def _publish_goal_markers(self) -> None:
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        specs = [
            (0, self.start_xy, (0.2, 0.5, 1.0, 1.0), 'start'),
            (1, self.exc_approach, (1.0, 0.5, 0.0, 1.0), 'active_exc_approach'),
            (2, self.con_approach, (0.1, 0.85, 0.3, 1.0), 'dump_approach'),
        ]
        for idx, pt in enumerate(self.exc_parts):
            specs.append((10 + idx, pt, (1.0, 0.35, 0.0, 0.85), f'exc_part_{idx + 1}'))
        for idx, (px, py), rgba, label in specs:
            m = Marker()
            m.header.frame_id = self.frame_id
            m.header.stamp = stamp
            m.ns = 'mission_goals'
            m.id = idx
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = px
            m.pose.position.y = py
            m.pose.position.z = 0.2
            m.pose.orientation.w = 1.0
            m.scale.x = 0.28
            m.scale.y = 0.28
            m.scale.z = 0.28
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            m.text = label
            arr.markers.append(m)

        # Sand disposal bin marker at construction dumping spot
        bin_marker = Marker()
        bin_marker.header.frame_id = self.frame_id
        bin_marker.header.stamp = stamp
        bin_marker.ns = 'mission_goals'
        bin_marker.id = 99
        bin_marker.type = Marker.CUBE
        bin_marker.action = Marker.ADD
        bin_marker.pose.position.x = self.con_target[0]
        bin_marker.pose.position.y = self.con_target[1]
        bin_marker.pose.position.z = 0.15
        bin_marker.pose.orientation.w = 1.0
        bin_marker.scale.x = 0.80
        bin_marker.scale.y = 0.90
        bin_marker.scale.z = 0.30
        bin_marker.color.r, bin_marker.color.g, bin_marker.color.b, bin_marker.color.a = (
            0.95, 0.80, 0.10, 0.85
        )
        bin_marker.text = 'sand_disposal_bin'
        arr.markers.append(bin_marker)
        self.marker_pub.publish(arr)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
