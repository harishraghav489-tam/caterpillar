#!/usr/bin/env python3
"""Regulated Pure Pursuit controller + recoverable navigation state machine."""

from enum import Enum
import json
import math
import os
from typing import List, Optional, Tuple

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point32, PolygonStamped, PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu
from std_msgs.msg import Int32, String
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray

from caterpillar_phase3.arena_generator import load_arena_config
from caterpillar_phase3.costmap_astar import CostmapConfig, GridMap, Waypoint3D, is_footprint_safe, is_turn_safe
from caterpillar_phase3.nav_controller import (
    SmoothControllerConfig,
    clamp,
    normalize_angle,
    predict_trajectory_safe,
    regulated_pure_pursuit_step,
)
from caterpillar_phase3.recovery_manager import (
    RecoveryConfig,
    RecoveryState,
    SafePoseHistory,
    SlipAndHoleDetector,
    StuckDetector,
    evaluate_alternative_routes,
    nearest_obstacle_distance,
    verify_rear_clearance,
)


class NavState(Enum):
    WAIT_FOR_LOCALIZATION = 'WAIT_FOR_LOCALIZATION'
    WAIT_FOR_COSTMAP = 'WAIT_FOR_COSTMAP'
    PLAN_PATH = 'PLAN_PATH'
    FOLLOW_PATH = 'FOLLOW_PATH'
    OBSTACLE_DETECTED = 'OBSTACLE_DETECTED'
    SLOW_DOWN = 'SLOW_DOWN'
    REPLAN = 'REPLAN'
    RECOVERY = 'RECOVERY'
    ALIGN_GOAL = 'ALIGN_GOAL'
    GOAL_REACHED = 'GOAL_REACHED'
    BLOCKED = 'BLOCKED'
    EMERGENCY_STOP = 'EMERGENCY_STOP'
    EXCAVATING = 'EXCAVATING'
    DUMPING = 'DUMPING'


def yaw_from_q(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def q_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


class MissionControllerNode(Node):
    """Single cmd_vel controller using Regulated Pure Pursuit & predictive rollout."""

    def __init__(self) -> None:
        super().__init__('mission_controller_node')

        default_arena = os.path.join(
            get_package_share_directory('caterpillar_phase3'), 'config', 'arena.yaml'
        )
        self.declare_parameter('arena_yaml', default_arena)
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('odom_topic', '/odometry/filtered')
        self.declare_parameter('wheel_odom_topic', '/wheel/odom')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('controller_frequency', 30.0)
        self.declare_parameter('minimum_linear_velocity', 0.0)
        self.declare_parameter('maximum_linear_velocity', 0.25)
        self.declare_parameter('minimum_drive_speed', 0.0)
        self.declare_parameter('maximum_reverse_velocity', 0.10)
        self.declare_parameter('minimum_angular_velocity', 0.0)
        self.declare_parameter('maximum_angular_velocity', 0.45)
        self.declare_parameter('minimum_lookahead_distance', 0.35)
        self.declare_parameter('maximum_lookahead_distance', 0.80)
        self.declare_parameter('lookahead_time', 1.5)
        self.declare_parameter('maximum_linear_acceleration', 0.20)
        self.declare_parameter('maximum_linear_deceleration', 0.40)
        self.declare_parameter('maximum_angular_acceleration', 0.60)
        self.declare_parameter('goal_position_tolerance', 0.08)
        self.declare_parameter('goal_heading_tolerance_deg', 4.0)
        self.declare_parameter('localization_timeout_sec', 0.75)
        self.declare_parameter('excavation_duration_sec', 3.0)
        self.declare_parameter('dumping_duration_sec', 3.0)
        self.declare_parameter('excavation_cmd_topic', '/esp32/excavation_cmd')
        self.declare_parameter('excavation_status_topic', '/esp32/excavation_status')
        self.declare_parameter('dumping_cmd_topic', '/esp32/dumping_cmd')
        self.declare_parameter('dumping_status_topic', '/esp32/dumping_status')
        self.declare_parameter('simulate_esp32_handshake', True)
        self.declare_parameter('loop_mission', True)

        arena_cfg = load_arena_config(str(self.get_parameter('arena_yaml').value))
        self.frame_id = str(self.get_parameter('frame_id').value)
        odom_topic = str(self.get_parameter('odom_topic').value)
        cmd_topic = str(self.get_parameter('cmd_vel_topic').value)

        ar, rb, dest = arena_cfg['arena'], arena_cfg['robot'], arena_cfg['destinations']
        self.front_ext, self.rear_ext = float(rb['front_overhang']), float(rb['rear_overhang'])
        self.left_ext, self.right_ext = float(rb['left_extent']), float(rb['right_extent'])
        uncert = float(rb['localization_uncertainty']) + float(rb['detection_uncertainty']) + float(rb['tracking_error'])
        self.costmap_cfg = CostmapConfig(
            origin_x=float(ar['grid_origin_x']), origin_y=float(ar['grid_origin_y']),
            arena_length_m=float(ar['length']), arena_width_m=float(ar['width']),
            resolution_m=float(ar['resolution']),
            robot_length_m=float(rb['length']), robot_width_m=float(rb['width']),
            front_overhang_m=self.front_ext, rear_overhang_m=self.rear_ext,
            left_extent_m=self.left_ext, right_extent_m=self.right_ext,
            safety_clearance_m=float(rb['safety_margin']),
            localization_detection_error_m=uncert,
            wall_clearance_m=float(rb['wall_clearance']),
        )

        self.min_drive_speed = float(self.get_parameter('minimum_drive_speed').value)
        freq = float(self.get_parameter('controller_frequency').value)
        self.dt = 1.0 / freq
        self.ctrl_cfg = SmoothControllerConfig(
            controller_frequency=freq,
            min_linear_vel=float(self.get_parameter('minimum_linear_velocity').value),
            max_linear_vel=float(self.get_parameter('maximum_linear_velocity').value),
            max_reverse_vel=float(self.get_parameter('maximum_reverse_velocity').value),
            min_angular_vel=float(self.get_parameter('minimum_angular_velocity').value),
            max_angular_vel=float(self.get_parameter('maximum_angular_velocity').value),
            min_lookahead_m=float(self.get_parameter('minimum_lookahead_distance').value),
            max_lookahead_m=float(self.get_parameter('maximum_lookahead_distance').value),
            lookahead_time_s=float(self.get_parameter('lookahead_time').value),
            max_lin_accel=float(self.get_parameter('maximum_linear_acceleration').value),
            max_lin_decel=float(self.get_parameter('maximum_linear_deceleration').value),
            max_ang_accel=float(self.get_parameter('maximum_angular_acceleration').value),
            goal_pos_tol_m=float(self.get_parameter('goal_position_tolerance').value),
            goal_yaw_tol_rad=math.radians(float(self.get_parameter('goal_heading_tolerance_deg').value)),
        )

        sp = arena_cfg['robot_spawn']
        self.start_pose = (float(sp['x']), float(sp['y']), float(sp['yaw']))
        ep, cp = dest['excavation_pose'], dest['construction_pose']
        # Drive straight to middle excavation pose and turn around ONCE (180 deg) so rear bucket faces deep corner
        self.legs = [
            ('EXCAVATION_POSE', (float(ep['x']), float(ep['y']), math.radians(float(ep['yaw_deg'])))),
            ('CONSTRUCTION_POSE', (float(cp['x']), float(cp['y']), math.radians(float(cp['yaw_deg'])))),
        ]
        self.leg_idx = 0
        self.berm = (float(arena_cfg['berm']['x']), float(arena_cfg['berm']['y']))

        self.loc_timeout = float(self.get_parameter('localization_timeout_sec').value)
        self.exc_dur = float(self.get_parameter('excavation_duration_sec').value)
        self.dump_dur = float(self.get_parameter('dumping_duration_sec').value)
        self.sim_esp32 = bool(self.get_parameter('simulate_esp32_handshake').value)
        self.loop_mission = bool(self.get_parameter('loop_mission').value)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.state = NavState.WAIT_FOR_LOCALIZATION
        self.failure_reason = ''
        self.current_pose: Optional[Tuple[float, float, float]] = None
        self.last_odom_time = None
        self.nav_grid: Optional[GridMap] = None
        self.raw_grid: Optional[GridMap] = None
        self.active_route: List[Waypoint3D] = []
        self.expected_version = 0
        self.pending_dirs: List[str] = []
        self.prev_cmd = (0.0, 0.0)
        self.recovery_attempts = 0
        self.max_recovery = 3
        self.consecutive_replans = 0
        self.declare_parameter('progress_timeout', 3.0)
        self.declare_parameter('minimum_progress_distance', 0.05)
        self.declare_parameter('minimum_commanded_velocity', 0.08)
        self.declare_parameter('minimum_commanded_angular_velocity', 0.05)
        self.declare_parameter('maximum_planning_failures', 3)
        self.declare_parameter('oscillation_timeout', 4.0)
        self.declare_parameter('reverse_step_distance', 0.25)
        self.declare_parameter('reverse_step_count', 2)
        self.declare_parameter('reverse_velocity', 0.12)
        self.declare_parameter('maximum_reverse_distance', 0.50)
        self.declare_parameter('reverse_pause_duration', 0.5)
        self.declare_parameter('reverse_step_timeout', 5.0)
        self.declare_parameter('maximum_recovery_attempts', 3)
        self.declare_parameter('maximum_total_reverse_distance', 1.00)
        self.declare_parameter('ekf_primary', True)
        self.declare_parameter('check_odom_on_slip', True)
        self.declare_parameter('check_imu_on_slip', True)
        self.declare_parameter('imu_angular_deadband', 0.0)
        self.declare_parameter('hole_tilt_rad', 0.14)
        self.declare_parameter('linear_slip_thresh_mps', 0.12)
        self.declare_parameter('angular_slip_thresh_rps', 0.55)
        self.declare_parameter('slip_debounce_s', 1.00)
        self.rec_cfg = RecoveryConfig(
            progress_timeout_s=float(self.get_parameter('progress_timeout').value),
            min_progress_dist_m=float(self.get_parameter('minimum_progress_distance').value),
            min_commanded_vel=float(self.get_parameter('minimum_commanded_velocity').value),
            min_commanded_angular_vel=float(self.get_parameter('minimum_commanded_angular_velocity').value),
            max_planning_failures=int(self.get_parameter('maximum_planning_failures').value),
            oscillation_timeout_s=float(self.get_parameter('oscillation_timeout').value),
            reverse_step_distance_m=float(self.get_parameter('reverse_step_distance').value),
            reverse_step_count=int(self.get_parameter('reverse_step_count').value),
            reverse_velocity_mps=float(self.get_parameter('reverse_velocity').value),
            max_reverse_distance_m=float(self.get_parameter('maximum_reverse_distance').value),
            reverse_pause_duration_s=float(self.get_parameter('reverse_pause_duration').value),
            reverse_step_timeout_s=float(self.get_parameter('reverse_step_timeout').value),
            max_recovery_attempts=int(self.get_parameter('maximum_recovery_attempts').value),
            max_total_reverse_distance_m=float(self.get_parameter('maximum_total_reverse_distance').value),
        )
        self.rec_state = RecoveryState.NORMAL_NAVIGATION
        self.safe_history = SafePoseHistory(max_length_m=self.rec_cfg.safe_history_max_dist_m)
        self.stuck_detector = StuckDetector(self.rec_cfg)
        self.slip_detector = SlipAndHoleDetector(
            hole_tilt_rad=float(self.get_parameter('hole_tilt_rad').value),
            linear_slip_thresh_mps=float(self.get_parameter('linear_slip_thresh_mps').value),
            angular_slip_thresh_rps=float(self.get_parameter('angular_slip_thresh_rps').value),
            debounce_s=float(self.get_parameter('slip_debounce_s').value),
            imu_angular_deadband=float(self.get_parameter('imu_angular_deadband').value),
        )
        self.wheel_linear_vel: Optional[float] = None
        self.wheel_angular_vel: Optional[float] = None
        self.ekf_linear_vel: Optional[float] = None
        self.ekf_angular_vel: Optional[float] = None
        self.imu_roll: Optional[float] = None
        self.imu_pitch: Optional[float] = None
        self.imu_wz: Optional[float] = None
        self.rec_step_start_pose: Optional[Tuple[float, float, float]] = None
        self.rec_step_start_time_s: float = 0.0
        self.rec_step_target_dist: float = 0.0
        self.rec_pause_until_s: float = 0.0
        self.total_reverse_dist_m: float = 0.0
        self.episode_reverse_dist_m: float = 0.0
        self.rec_corridor: List[Tuple[float, float, float]] = []
        self.nearest_rear_obs_m: float = 9.0
        self.rec_selected_route: List[Waypoint3D] = []
        self.rec_alt_routes: List[List[Waypoint3D]] = []
        self.last_goal_sent = None
        self.last_goal_pub_wall = 0.0
        self.task_start = None
        self.exc_done = False
        self.dump_done = False
        self.sim_sent = False
        self.emergency_stop = False

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)
        self.goal_pub = self.create_publisher(PoseStamped, '/mission_goal', 10)
        self.replan_pub = self.create_publisher(String, '/replan_request', 10)
        self.state_pub = self.create_publisher(String, '/mission_state', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/goal_markers', 10)
        self.footprint_pub = self.create_publisher(PolygonStamped, '/robot_footprint', 10)
        self.la_pub = self.create_publisher(Marker, '/controller/lookahead_marker', 10)
        self.pred_pub = self.create_publisher(Path, '/controller/predicted_trajectory', 10)
        self.unsafe_pub = self.create_publisher(Path, '/controller/unsafe_trajectory', 10)
        self.debug_pub = self.create_publisher(Marker, '/controller/debug_text', 10)
        self.rec_status_pub = self.create_publisher(String, '/recovery/status', 10)
        self.slip_status_pub = self.create_publisher(String, '/recovery/slip_status', 10)
        self.rec_attempt_pub = self.create_publisher(Int32, '/recovery/attempt_count', 10)
        self.rec_rev_path_pub = self.create_publisher(Path, '/recovery/reverse_path', 10)
        self.rec_hist_pub = self.create_publisher(Path, '/recovery/safe_pose_history', 10)
        self.rec_reason_pub = self.create_publisher(String, '/recovery/failure_reason', 10)
        self.rec_sel_pub = self.create_publisher(Path, '/recovery/selected_route', 10)
        self.rec_markers_pub = self.create_publisher(MarkerArray, '/recovery/markers', 10)
        self.nav_status_pub = self.create_publisher(String, '/navigation/status', 10)
        self.failed_app_pub = self.create_publisher(String, '/recovery/failed_approach', 10)
        self.refresh_pub = self.create_publisher(String, '/recovery/refresh_request', 10)

        exc_cmd_t = str(self.get_parameter('excavation_cmd_topic').value)
        exc_stat_t = str(self.get_parameter('excavation_status_topic').value)
        dump_cmd_t = str(self.get_parameter('dumping_cmd_topic').value)
        dump_stat_t = str(self.get_parameter('dumping_status_topic').value)
        self.exc_cmd_pub = self.create_publisher(String, exc_cmd_t, 10)
        self.dump_cmd_pub = self.create_publisher(String, dump_cmd_t, 10)
        self.sim_exc_pub = self.create_publisher(String, exc_stat_t, 10)
        self.sim_dump_pub = self.create_publisher(String, dump_stat_t, 10)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        wheel_odom_topic = str(self.get_parameter('wheel_odom_topic').value)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self._odom_cb, 10)
        self.wheel_sub = self.create_subscription(Odometry, wheel_odom_topic, self._wheel_cb, 10)
        self.imu_sub = self.create_subscription(Imu, '/imu/data', self._imu_cb, 10)
        self.nav_sub = self.create_subscription(OccupancyGrid, '/navigation_costmap', self._nav_cb, latched)
        self.raw_sub = self.create_subscription(OccupancyGrid, '/raw_costmap', self._raw_cb, latched)
        self.path_sub = self.create_subscription(Path, '/smoothed_path', self._path_cb, 10)
        self.meta_sub = self.create_subscription(String, '/planned_directions', self._meta_cb, 10)
        self.exc_sub = self.create_subscription(String, exc_stat_t, self._exc_cb, 10)
        self.dump_sub = self.create_subscription(String, dump_stat_t, self._dump_cb, 10)

        self.timer = self.create_timer(self.dt, self._control_loop)
        self.viz_timer = self.create_timer(0.5, self._publish_visuals)
        self.get_logger().info('[CONTROLLER] Regulated Pure Pursuit MissionControllerNode active at 30 Hz.')

    def _odom_cb(self, msg: Odometry) -> None:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        oyaw = yaw_from_q(q.x, q.y, q.z, q.w)
        try:
            tf = self.tf_buffer.lookup_transform(self.frame_id, msg.header.frame_id or 'odom', rclpy.time.Time())
            tx, ty = tf.transform.translation.x, tf.transform.translation.y
            tq = tf.transform.rotation
            tyaw = yaw_from_q(tq.x, tq.y, tq.z, tq.w)
            self.current_pose = (tx + p.x * math.cos(tyaw) - p.y * math.sin(tyaw), ty + p.x * math.sin(tyaw) + p.y * math.cos(tyaw), normalize_angle(tyaw + oyaw))
        except Exception:
            self.current_pose = (p.x + self.start_pose[0], p.y + self.start_pose[1], oyaw)
        self.ekf_linear_vel = float(msg.twist.twist.linear.x)
        self.ekf_angular_vel = float(msg.twist.twist.angular.z)
        self.last_odom_time = self.get_clock().now()
        if self.nav_grid is not None and self.current_pose is not None and self.rec_state == RecoveryState.NORMAL_NAVIGATION:
            self.safe_history.add(
                self.current_pose[0], self.current_pose[1], self.current_pose[2],
                self.last_odom_time.nanoseconds / 1e9, self.nav_grid, self.costmap_cfg,
            )

    def _wheel_cb(self, msg: Odometry) -> None:
        self.wheel_linear_vel = float(msg.twist.twist.linear.x)
        self.wheel_angular_vel = float(msg.twist.twist.angular.z)

    def _imu_cb(self, msg: Imu) -> None:
        q = msg.orientation
        sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
        cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        self.imu_roll = math.atan2(sinr_cosp, cosr_cosp)
        sinp = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
        self.imu_pitch = math.asin(sinp)
        self.imu_wz = float(msg.angular_velocity.z)

    def _nav_cb(self, msg: OccupancyGrid) -> None:
        self.nav_grid = GridMap(msg.info.width, msg.info.height, msg.info.resolution, msg.info.origin.position.x, msg.info.origin.position.y, list(msg.data))

    def _raw_cb(self, msg: OccupancyGrid) -> None:
        self.raw_grid = GridMap(msg.info.width, msg.info.height, msg.info.resolution, msg.info.origin.position.x, msg.info.origin.position.y, list(msg.data))

    def _meta_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            ver = int(data.get('version', 0))
            if ver < self.expected_version:
                return
            self.expected_version = ver
            self.pending_dirs = list(data.get('directions', []))
        except Exception:
            pass

    def _path_cb(self, msg: Path) -> None:
        if not msg.poses:
            if self.state in (NavState.PLAN_PATH, NavState.FOLLOW_PATH, NavState.REPLAN, NavState.RECOVERY):
                self._enter_blocked('No safe path available')
            return

        dirs = self.pending_dirs if len(self.pending_dirs) == len(msg.poses) else ['forward'] * len(msg.poses)
        self.active_route = [
            Waypoint3D(
                ps.pose.position.x, ps.pose.position.y,
                yaw_from_q(ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w),
                d,
            )
            for ps, d in zip(msg.poses, dirs)
        ]
        self.recovery_attempts = 0
        self.failure_reason = ''
        if self.state in (NavState.PLAN_PATH, NavState.REPLAN, NavState.BLOCKED, NavState.RECOVERY):
            self.state = NavState.FOLLOW_PATH

    def _exc_cb(self, msg: String) -> None:
        if msg.data.strip().lower() == 'excavating finished':
            self.exc_done = True

    def _dump_cb(self, msg: String) -> None:
        if msg.data.strip().lower() == 'dumping finished':
            self.dump_done = True

    def _publish_cmd(self, v: float, w: float) -> None:
        self.prev_cmd = (v, w)
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.cmd_pub.publish(t)

    def _enter_blocked(self, reason: str) -> None:
        self._publish_cmd(0.0, 0.0)
        self.failure_reason = reason
        self.stuck_detector.record_planning_failure(self.current_pose[:2] if self.current_pose else None)
        if self.recovery_attempts < self.rec_cfg.max_recovery_attempts and self.total_reverse_dist_m < self.rec_cfg.max_total_reverse_distance_m:
            self.recovery_attempts += 1
            self.episode_reverse_dist_m = 0.0
            self.rec_state = RecoveryState.STUCK_DETECTED
            self.state = NavState.RECOVERY
            self.get_logger().warn('[RECOVERY] Robot stuck detected')
            self.get_logger().warn('[RECOVERY] Stopping robot')
            if self.current_pose is not None:
                fa = String()
                fa.data = json.dumps({'x': self.current_pose[0], 'y': self.current_pose[1], 'radius': self.rec_cfg.failed_approach_radius_m, 'penalty': self.rec_cfg.failed_approach_penalty, 'ttl': self.rec_cfg.failed_approach_ttl_s})
                self.failed_app_pub.publish(fa)
        else:
            self.rec_state = RecoveryState.SAFE_STOP
            self.state = NavState.BLOCKED
            self.get_logger().error(f'[SAFETY] {reason} -> SAFE_STOP', throttle_duration_sec=3.0)

    def _send_goal(self, goal: Tuple[float, float, float]) -> None:
        now_wall = self.get_clock().now().nanoseconds / 1e9
        if self.last_goal_sent == goal and (now_wall - self.last_goal_pub_wall) < 1.5:
            return
        msg = PoseStamped()
        msg.header.frame_id, msg.header.stamp = self.frame_id, self.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y = goal[0], goal[1]
        qx, qy, qz, qw = q_from_yaw(goal[2])
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = qx, qy, qz, qw
        self.goal_pub.publish(msg)
        self.last_goal_sent = goal
        self.last_goal_pub_wall = now_wall

    def _publish_traj(self, traj: List[Tuple[float, float, float]], safe_ok: bool, la_pt: Tuple[float, float]) -> None:
        stamp = self.get_clock().now().to_msg()
        pmsg = Path()
        pmsg.header.frame_id, pmsg.header.stamp = self.frame_id, stamp
        for x, y, yaw in traj:
            ps = PoseStamped()
            ps.header = pmsg.header
            ps.pose.position.x, ps.pose.position.y = x, y
            qx, qy, qz, qw = q_from_yaw(yaw)
            ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = qx, qy, qz, qw
            pmsg.poses.append(ps)
        (self.pred_pub if safe_ok else self.unsafe_pub).publish(pmsg)

        m = Marker()
        m.header.frame_id, m.header.stamp = self.frame_id, stamp
        m.ns, m.id, m.type, m.action = 'lookahead', 0, Marker.SPHERE, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = la_pt[0], la_pt[1], 0.25
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.20
        m.color.r, m.color.g, m.color.b, m.color.a = (0.65, 0.15, 0.90, 0.95)  # Purple
        self.la_pub.publish(m)

    def _control_loop(self) -> None:
        now_s = self.get_clock().now().nanoseconds / 1e9
        smsg = String()
        smsg.data = self.state.value
        self.state_pub.publish(smsg)
        self.nav_status_pub.publish(smsg)

        rs = String()
        rs.data = self.rec_state.value
        self.rec_status_pub.publish(rs)
        ac = Int32()
        ac.data = self.recovery_attempts
        self.rec_attempt_pub.publish(ac)
        fr = String()
        fr.data = self.failure_reason
        self.rec_reason_pub.publish(fr)

        if self.emergency_stop:
            self.state = NavState.EMERGENCY_STOP
            self._publish_cmd(0.0, 0.0)
            return

        loc_ok = self.current_pose is not None and self.last_odom_time is not None and (
            (self.get_clock().now() - self.last_odom_time).nanoseconds / 1e9 <= self.loc_timeout
        )
        if not loc_ok:
            self._publish_cmd(0.0, 0.0)
            self.failure_reason = 'Localization missing or stale'
            self.state = NavState.WAIT_FOR_LOCALIZATION
            return

        if self.nav_grid is None:
            self._publish_cmd(0.0, 0.0)
            self.state = NavState.WAIT_FOR_COSTMAP
            return

        if self.state in (NavState.WAIT_FOR_LOCALIZATION, NavState.WAIT_FOR_COSTMAP):
            self.failure_reason = ''
            self.state = NavState.PLAN_PATH

        leg_name, goal = self.legs[self.leg_idx]

        if self.state == NavState.PLAN_PATH:
            self._publish_cmd(0.0, 0.0)
            self._send_goal(goal)
            return

        if self.state == NavState.FOLLOW_PATH:
            if not self.active_route:
                self.state = NavState.REPLAN
                return
            dist_goal = math.hypot(goal[0] - self.current_pose[0], goal[1] - self.current_pose[1])
            if dist_goal <= self.ctrl_cfg.goal_pos_tol_m + 0.12:
                self.state = NavState.ALIGN_GOAL
                return

            v, w, la_pt, curv, traj, safe_ok = regulated_pure_pursuit_step(
                self.current_pose, self.prev_cmd, self.active_route, self.nav_grid, self.costmap_cfg, self.ctrl_cfg, self.dt
            )
            if not safe_ok and self.raw_grid is not None:
                # Tight obstacle situation: check actual obstacles only when inflated map has no safe move
                v, w, la_pt, curv, traj, safe_ok = regulated_pure_pursuit_step(
                    self.current_pose, self.prev_cmd, self.active_route, self.raw_grid, self.costmap_cfg, self.ctrl_cfg, self.dt
                )
            self._publish_traj(traj, safe_ok, la_pt)
            if not safe_ok:
                # Stopped at obstacle: turn using only Z-axis if safe on raw obstacle map, then replan
                turn_g = self.raw_grid if self.raw_grid is not None else self.nav_grid
                rx, ry, ryaw = self.current_pose
                for delta in (0.35, -0.35):
                    if is_turn_safe(turn_g, rx, ry, ryaw, ryaw + delta, self.costmap_cfg):
                        self._publish_cmd(0.0, 0.40 if delta > 0 else -0.40)
                        r = String()
                        r.data = 'z_turn_replan'
                        self.replan_pub.publish(r)
                        self.state = NavState.REPLAN
                        return
                self._publish_cmd(0.0, 0.0)
                self.consecutive_replans += 1
                if self.consecutive_replans >= 3:
                    self._enter_blocked('Repeated predictive collision')
                    return
                self.state = NavState.REPLAN
                r = String()
                r.data = 'predictive_collision'
                self.replan_pub.publish(r)
                return

            if abs(v) > 0.01 or abs(w) > 0.01:
                self.consecutive_replans = 0
                self.stuck_detector.reset_planning_failures()
            slip_hit, slip_event, slip_reason = self.slip_detector.update(
                now_s, v, self.ekf_linear_vel, self.ekf_angular_vel,
                self.wheel_linear_vel, self.wheel_angular_vel,
                self.imu_roll, self.imu_pitch, self.imu_wz, intentional_stop=False,
            )
            s_msg = String()
            s_msg.data = json.dumps({
                'event': slip_event,
                'triggered': slip_hit,
                'roll_deg': round(math.degrees(self.imu_roll), 2) if self.imu_roll is not None else None,
                'pitch_deg': round(math.degrees(self.imu_pitch), 2) if self.imu_pitch is not None else None,
                'wheel_v': self.wheel_linear_vel,
                'ekf_v': self.ekf_linear_vel,
                'wheel_w': self.wheel_angular_vel,
                'imu_wz': self.imu_wz,
                'reason': slip_reason,
            })
            self.slip_status_pub.publish(s_msg)
            if slip_hit:
                self.get_logger().warn(f'[RECOVERY] {slip_reason} -> reversing 0.3-0.5 m & replanning')
                self.slip_detector.reset()
                self._enter_blocked(slip_reason)
                return

            stuck, stuck_reason = self.stuck_detector.update(
                self.current_pose, v, w, now_s, intentional_stop=False, wheel_v=self.wheel_linear_vel
            )
            if stuck:
                self._enter_blocked(stuck_reason)
                return
            self._publish_cmd(v, w)
            self.get_logger().info(
                f'[CONTROLLER] Linear X: {v:.2f} | Angular Z: {w:.2f}', throttle_duration_sec=1.0
            )
            return

        if self.state == NavState.REPLAN:
            self._publish_cmd(0.0, 0.0)
            self.last_goal_sent = None
            self._send_goal(goal)
            return

        if self.state == NavState.RECOVERY:
            self._run_recovery_step(goal, now_s)
            return

        if self.state == NavState.BLOCKED:
            self._publish_cmd(0.0, 0.0)
            return

        if self.state == NavState.ALIGN_GOAL:
            herr = normalize_angle(goal[2] - self.current_pose[2])
            if abs(herr) <= self.ctrl_cfg.goal_yaw_tol_rad:
                self._publish_cmd(0.0, 0.0)
                self.state = NavState.GOAL_REACHED
            else:
                self._publish_cmd(0.0, clamp(1.2 * herr, -self.ctrl_cfg.max_angular_vel, self.ctrl_cfg.max_angular_vel))
            return

        if self.state == NavState.GOAL_REACHED:
            self._publish_cmd(0.0, 0.0)
            self.active_route = []
            self.last_goal_sent = None
            if leg_name == 'EXCAVATION_STAGING':
                self.leg_idx = 1
                self.state = NavState.PLAN_PATH
            elif leg_name == 'EXCAVATION_POSE':
                print('Excavation area reached', flush=True)
                m = String()
                m.data = 'excavating area reached'
                self.exc_cmd_pub.publish(m)
                self.exc_done = False
                self.sim_sent = False
                self.task_start = self.get_clock().now()
                self.state = NavState.EXCAVATING
            elif leg_name == 'CONSTRUCTION_POSE':
                print('Construction area reached', flush=True)
                m = String()
                m.data = 'construction area reached'
                self.dump_cmd_pub.publish(m)
                self.dump_done = False
                self.sim_sent = False
                self.task_start = self.get_clock().now()
                self.state = NavState.DUMPING
            return

        if self.state == NavState.EXCAVATING:
            self._publish_cmd(0.0, 0.0)
            if self.sim_esp32 and not self.sim_sent and ((self.get_clock().now() - self.task_start).nanoseconds / 1e9 >= self.exc_dur):
                m = String()
                m.data = 'excavating finished'
                self.sim_exc_pub.publish(m)
                self.sim_sent = True
            if self.exc_done:
                print('Excavating finished', flush=True)
                self.leg_idx = 1
                self.state = NavState.PLAN_PATH
            return

        if self.state == NavState.DUMPING:
            self._publish_cmd(0.0, 0.0)
            if self.sim_esp32 and not self.sim_sent and ((self.get_clock().now() - self.task_start).nanoseconds / 1e9 >= self.dump_dur):
                m = String()
                m.data = 'dumping finished'
                self.sim_dump_pub.publish(m)
                self.sim_sent = True
            if self.dump_done:
                print('Dumping finished', flush=True)
                self.active_route = []
                self.last_goal_sent = None
                self.recovery_attempts = 0
                self.exc_done = False
                self.dump_done = False
                self.leg_idx = 0
                self.state = NavState.PLAN_PATH if self.loop_mission else NavState.GOAL_REACHED
            return

    def _run_recovery_step(self, goal: Tuple[float, float, float], now_s: float) -> None:
        """Non-blocking 2-step odometry-feedback reverse recovery state machine."""
        rx, ry, ryaw = self.current_pose

        if self.rec_state == RecoveryState.STUCK_DETECTED:
            self._publish_cmd(0.0, 0.0)
            self.rec_state = RecoveryState.STOP_ROBOT
            return

        if self.rec_state == RecoveryState.STOP_ROBOT:
            self._publish_cmd(0.0, 0.0)
            self.get_logger().info(
                f'[RECOVERY] EKF check: x={rx:.2f}, y={ry:.2f}, yaw={math.degrees(ryaw):.1f}deg, '
                f'ekf_v={self.ekf_linear_vel}, wheel_v={self.wheel_linear_vel}, imu_wz={self.imu_wz}'
            )
            self.slip_detector.reset()
            self.get_logger().info('[RECOVERY] Initiating checked slight reverse before replanning')
            self.rec_state = RecoveryState.CHECK_REAR_CLEARANCE
            return

        if self.rec_state in (RecoveryState.CHECK_REAR_CLEARANCE, RecoveryState.CHECK_REAR_CLEARANCE_2):
            self._publish_cmd(0.0, 0.0)
            step_num = 1 if self.rec_state == RecoveryState.CHECK_REAR_CLEARANCE else 2
            # Up to 0.50 m wall-safe & obstacle-safe reverse (verified by verify_rear_clearance)
            req = 0.50
            self.get_logger().info(
                f'[RECOVERY] Attempt {self.recovery_attempts} (step {step_num}): wall-safe reverse target {req:.2f} m'
            )
            ok, safe_d, corridor, nearest_d, reason = verify_rear_clearance(
                self.current_pose, req, self.nav_grid, self.costmap_cfg, self.safe_history, self.rec_cfg.braking_clearance_m
            )
            self.rec_corridor = corridor
            self.nearest_rear_obs_m = nearest_d
            if not ok or safe_d < 0.08:
                # Try safe in-place rotation or select alternative route if rear is blocked
                self.failure_reason = reason or 'Rear clearance blocked'
                self.rec_state = RecoveryState.SELECT_ALTERNATIVE_ROUTE
                return
            self.rec_step_start_pose = self.current_pose
            self.rec_step_start_time_s = now_s
            self.rec_step_target_dist = safe_d
            if step_num == 1:
                self.get_logger().info('[RECOVERY] Reverse step 1 started')
                self.rec_state = RecoveryState.REVERSE_STEP_1
            else:
                self.get_logger().info('[RECOVERY] Reverse step 2 started')
                self.rec_state = RecoveryState.REVERSE_STEP_2
            return

        if self.rec_state in (RecoveryState.REVERSE_STEP_1, RecoveryState.REVERSE_STEP_2):
            step_num = 1 if self.rec_state == RecoveryState.REVERSE_STEP_1 else 2
            sx, sy, syaw = self.rec_step_start_pose
            moved = math.hypot(rx - sx, ry - sy)
            # Continuous rear clearance & timeout safety check
            ok_live, _, _, nearest_d, reason = verify_rear_clearance(
                self.current_pose, 0.12, self.nav_grid, self.costmap_cfg, self.safe_history, self.rec_cfg.braking_clearance_m
            )
            self.nearest_rear_obs_m = nearest_d
            if not ok_live:
                self._publish_cmd(0.0, 0.0)
                self.failure_reason = f'Reverse aborted: {reason}'
                self.rec_state = RecoveryState.UPDATE_LOCALIZATION_1 if step_num == 1 else RecoveryState.UPDATE_LOCALIZATION_2
                return
            if (now_s - self.rec_step_start_time_s) >= self.rec_cfg.reverse_step_timeout_s:
                self._publish_cmd(0.0, 0.0)
                self.failure_reason = f'Reverse step {step_num} timeout'
                self.rec_state = RecoveryState.UPDATE_LOCALIZATION_1 if step_num == 1 else RecoveryState.UPDATE_LOCALIZATION_2
                return
            if moved >= self.rec_step_target_dist:
                self._publish_cmd(0.0, 0.0)
                self.episode_reverse_dist_m += moved
                self.total_reverse_dist_m += moved
                self.rec_pause_until_s = now_s + self.rec_cfg.reverse_pause_duration_s
                self.get_logger().info(f'[RECOVERY] Reverse step {step_num} completed')
                self.rec_state = RecoveryState.UPDATE_LOCALIZATION_1 if step_num == 1 else RecoveryState.UPDATE_LOCALIZATION_2
                return
            # Maintain heading with gentle angular correction while reversing
            herr = normalize_angle(syaw - ryaw)
            self._publish_cmd(-self.rec_cfg.reverse_velocity_mps, clamp(0.8 * herr, -0.25, 0.25))
            return

        if self.rec_state in (RecoveryState.UPDATE_LOCALIZATION_1, RecoveryState.UPDATE_LOCALIZATION_2):
            self._publish_cmd(0.0, 0.0)
            if now_s < self.rec_pause_until_s:
                return
            self.get_logger().info('[RECOVERY] Updating robot pose')
            self.get_logger().info(f'[RECOVERY] Current X: {rx:.3f}')
            self.get_logger().info(f'[RECOVERY] Current Y: {ry:.3f}')
            self.get_logger().info(f'[RECOVERY] Current yaw: {math.degrees(ryaw):.1f} deg')
            rf = String()
            rf.data = 'refresh'
            self.refresh_pub.publish(rf)
            if self.rec_state == RecoveryState.UPDATE_LOCALIZATION_1:
                route, alts, _ = evaluate_alternative_routes(self.current_pose, goal, self.nav_grid, self.costmap_cfg, raw_grid=self.raw_grid)
                if route is not None:
                    self.rec_selected_route = route
                    self.rec_alt_routes = alts
                    self.active_route = route
                    self.rec_state = RecoveryState.RESUME_NAVIGATION
                else:
                    self.rec_state = RecoveryState.CHECK_REAR_CLEARANCE_2
            else:
                self.rec_state = RecoveryState.SELECT_ALTERNATIVE_ROUTE
            return

        if self.rec_state == RecoveryState.REFRESH_COSTMAP:
            self._publish_cmd(0.0, 0.0)
            self.rec_state = RecoveryState.SELECT_ALTERNATIVE_ROUTE
            return

        if self.rec_state in (RecoveryState.SELECT_ALTERNATIVE_ROUTE, RecoveryState.REPLAN_PATH):
            self._publish_cmd(0.0, 0.0)
            self.get_logger().info('[RECOVERY] Calculating alternative path')
            route, alts, desc = evaluate_alternative_routes(self.current_pose, goal, self.nav_grid, self.costmap_cfg, raw_grid=self.raw_grid)
            if route is not None:
                self.rec_selected_route = route
                self.rec_alt_routes = alts
                self.active_route = route
                self.rec_state = RecoveryState.RESUME_NAVIGATION
                self.get_logger().info(f'[RECOVERY] New path generated ({desc})')
            else:
                self.rec_state = RecoveryState.RECOVERY_FAILED
            return

        if self.rec_state == RecoveryState.VALIDATE_PATH:
            self._publish_cmd(0.0, 0.0)
            self.rec_state = RecoveryState.RESUME_NAVIGATION
            return

        if self.rec_state == RecoveryState.RESUME_NAVIGATION:
            self.get_logger().info('[RECOVERY] Resuming navigation')
            self.consecutive_replans = 0
            self.stuck_detector.reset_progress(self.current_pose, now_s)
            self.stuck_detector.reset_planning_failures()
            self.rec_state = RecoveryState.NORMAL_NAVIGATION
            self.state = NavState.FOLLOW_PATH
            return

        if self.rec_state in (RecoveryState.RECOVERY_FAILED, RecoveryState.SAFE_STOP):
            self._publish_cmd(0.0, 0.0)
            if self.rec_state == RecoveryState.RECOVERY_FAILED:
                # Do not stop: increase attempt and retry with exponentially larger reverse (0.20 -> 0.40 -> 0.80 -> 1.60 m)
                self.recovery_attempts += 1
                self.episode_reverse_dist_m = 0.0
                next_dist = min(1.60, 0.20 * (2 ** max(0, self.recovery_attempts - 1)))
                self.get_logger().warn(f'[RECOVERY] Retrying with exponential reverse {next_dist:.2f} m (attempt {self.recovery_attempts})')
                self.rec_state = RecoveryState.CHECK_REAR_CLEARANCE
                return
            self.rec_state = RecoveryState.SAFE_STOP
            self.state = NavState.BLOCKED
            self.get_logger().error(f'[RECOVERY] SAFE_STOP: {self.failure_reason or "No feasible recovery route"}', throttle_duration_sec=3.0)
            return

    def _publish_visuals(self) -> None:
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        for idx, ((_, pt), rgba) in enumerate(zip(self.legs, [(1.0, 0.7, 0.1, 1.0), (1.0, 0.3, 0.4, 1.0), (0.2, 0.6, 1.0, 1.0)])):
            m = Marker()
            m.header.frame_id, m.header.stamp = self.frame_id, stamp
            m.ns, m.id, m.type, m.action = 'goals', idx, Marker.SPHERE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = pt[0], pt[1], 0.18
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.24
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            arr.markers.append(m)
        self.marker_pub.publish(arr)

        fp = PolygonStamped()
        fp.header.frame_id, fp.header.stamp = 'base_link', stamp
        fp.polygon.points = [
            Point32(x=self.front_ext, y=self.left_ext, z=0.0),
            Point32(x=-self.rear_ext, y=self.left_ext, z=0.0),
            Point32(x=-self.rear_ext, y=-self.right_ext, z=0.0),
            Point32(x=self.front_ext, y=-self.right_ext, z=0.0),
        ]
        self.footprint_pub.publish(fp)

        dbg = Marker()
        dbg.header.frame_id, dbg.header.stamp = self.frame_id, stamp
        dbg.ns, dbg.id, dbg.type, dbg.action = 'debug_text', 0, Marker.TEXT_VIEW_FACING, Marker.ADD
        dbg.pose.position.x, dbg.pose.position.y, dbg.pose.position.z = 4.5, 0.45, 0.5
        dbg.pose.orientation.w = 1.0
        dbg.scale.z = 0.22
        dbg.color.r = dbg.color.g = dbg.color.b = dbg.color.a = 1.0
        px, py, pyaw = self.current_pose if self.current_pose else (0.0, 0.0, 0.0)
        rem_rev = max(0.0, self.rec_cfg.max_reverse_distance_m - self.episode_reverse_dist_m)
        dbg.text = (
            f'State: {self.state.value} | Rec: {self.rec_state.value} ({self.recovery_attempts}/{self.rec_cfg.max_recovery_attempts}) | '
            f'Rev: {self.episode_reverse_dist_m:.2f}m (rem {rem_rev:.2f}m) | RearObs: {self.nearest_rear_obs_m:.2f}m | '
            f'Pose: ({px:.2f}, {py:.2f}, {math.degrees(pyaw):.0f}deg) | Cmd: vx={self.prev_cmd[0]:.2f}, wz={self.prev_cmd[1]:.2f}'
        )
        self.debug_pub.publish(dbg)

        # Publish recovery paths & markers for RViz
        def _mk_path(pts):
            p = Path()
            p.header.frame_id, p.header.stamp = self.frame_id, stamp
            for x, y, yaw in pts:
                ps = PoseStamped()
                ps.header = p.header
                ps.pose.position.x, ps.pose.position.y = x, y
                qx, qy, qz, qw = q_from_yaw(yaw)
                ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = qx, qy, qz, qw
                p.poses.append(ps)
            return p

        self.rec_rev_path_pub.publish(_mk_path(self.rec_corridor))
        self.rec_hist_pub.publish(_mk_path([(e.x, e.y, e.yaw) for e in self.safe_history.entries]))
        self.rec_sel_pub.publish(_mk_path([(w.x, w.y, w.yaw) for w in self.rec_selected_route]))

        rm = MarkerArray()
        for idx, pt in enumerate(self.rec_corridor):
            m = Marker()
            m.header.frame_id, m.header.stamp = self.frame_id, stamp
            m.ns, m.id, m.type, m.action = 'recovery_waypoints', idx, Marker.SPHERE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = pt[0], pt[1], 0.14
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.14
            m.color.r, m.color.g, m.color.b, m.color.a = (1.0, 0.90, 0.10, 0.95)  # Yellow
            rm.markers.append(m)
        self.rec_markers_pub.publish(rm)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            try:
                node._publish_cmd(0.0, 0.0)
            except Exception:
                pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
