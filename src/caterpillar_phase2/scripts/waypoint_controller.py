#!/usr/bin/env python3
"""Simple fixed-waypoint controller for Phase 2 Caterpillar robot simulation."""

from enum import Enum
import math

from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray


class MissionState(Enum):
    """Finite-state machine states for the Phase 2 waypoint test."""

    WAIT_FOR_ODOM = 0
    GO_TO_EXCAVATION = 1
    PAUSE_AT_EXCAVATION = 2
    GO_TO_CONSTRUCTION = 3
    DONE = 4


def normalize_angle(angle: float) -> float:
    """Wrap an angle in radians into [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """Extract planar yaw (rad) from a quaternion."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def clamp(value: float, limit: float) -> float:
    """Clamp value symmetrically to [-limit, limit]."""
    return max(-limit, min(limit, value))


class WaypointController(Node):
    """Drives the robot from fixed start -> excavation -> pause -> construction."""

    def __init__(self) -> None:
        super().__init__('waypoint_controller')

        # Declare configurable parameters
        self.declare_parameter('odom_topic', '/odometry/filtered')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('odom_frame', 'odom')

        self.declare_parameter('start_x', 0.0)
        self.declare_parameter('start_y', 0.0)
        self.declare_parameter('start_yaw', 0.0)

        self.declare_parameter('robot_half_length_m', 0.60)
        self.declare_parameter('bucket_reach_m', 0.60)

        self.declare_parameter('excavation_target_x', 5.7)
        self.declare_parameter('excavation_target_y', 1.1)
        self.declare_parameter('construction_target_x', 5.7)
        self.declare_parameter('construction_target_y', -1.1)

        self.declare_parameter('excavation_pause_sec', 3.0)
        self.declare_parameter('position_tolerance_m', 0.12)
        self.declare_parameter('heading_tolerance_rad', 0.12)
        self.declare_parameter('max_linear_speed', 0.45)
        self.declare_parameter('max_angular_speed', 0.80)
        self.declare_parameter('kp_linear', 0.80)
        self.declare_parameter('kp_angular', 1.60)
        self.declare_parameter('control_rate_hz', 20.0)

        odom_topic = self.get_parameter('odom_topic').value
        cmd_vel_topic = self.get_parameter('cmd_vel_topic').value
        self.odom_frame = self.get_parameter('odom_frame').value

        self.start_x = float(self.get_parameter('start_x').value)
        self.start_y = float(self.get_parameter('start_y').value)
        self.start_yaw = float(self.get_parameter('start_yaw').value)

        half_len = float(self.get_parameter('robot_half_length_m').value)
        bucket_reach = float(self.get_parameter('bucket_reach_m').value)
        front_reach = half_len + bucket_reach

        self.exc_target = (
            float(self.get_parameter('excavation_target_x').value),
            float(self.get_parameter('excavation_target_y').value),
        )
        self.con_target = (
            float(self.get_parameter('construction_target_x').value),
            float(self.get_parameter('construction_target_y').value),
        )

        # Stopping poses keep the front bucket tip at the target without driving over it
        self.exc_stop = (self.exc_target[0] - front_reach, self.exc_target[1])
        self.con_stop = (self.con_target[0] - front_reach, self.con_target[1])

        self.pause_sec = float(self.get_parameter('excavation_pause_sec').value)
        self.pos_tol = float(self.get_parameter('position_tolerance_m').value)
        self.max_lin = float(self.get_parameter('max_linear_speed').value)
        self.max_ang = float(self.get_parameter('max_angular_speed').value)
        self.kp_lin = float(self.get_parameter('kp_linear').value)
        self.kp_ang = float(self.get_parameter('kp_angular').value)
        rate_hz = float(self.get_parameter('control_rate_hz').value)

        self.state = MissionState.WAIT_FOR_ODOM
        self.pause_start_time = None
        self.current_pose = None  # (x, y, yaw)

        self.cmd_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/waypoint_markers', 10)
        self.path_pub = self.create_publisher(Path, '/planned_path', 10)
        self.odom_sub = self.create_subscription(
            Odometry, odom_topic, self._odom_callback, 10
        )

        self.control_timer = self.create_timer(1.0 / rate_hz, self._control_loop)
        self.viz_timer = self.create_timer(1.0, self._publish_visuals)

        self.get_logger().info(
            f'WaypointController initialized. Start=({self.start_x:.2f}, {self.start_y:.2f}), '
            f'Excavation stop=({self.exc_stop[0]:.2f}, {self.exc_stop[1]:.2f}), '
            f'Construction stop=({self.con_stop[0]:.2f}, {self.con_stop[1]:.2f}) '
            f'[front_reach={front_reach:.2f} m]'
        )

    def _odom_callback(self, msg: Odometry) -> None:
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        yaw = yaw_from_quaternion(ori.x, ori.y, ori.z, ori.w)
        self.current_pose = (pos.x, pos.y, yaw)

    def _publish_stop(self) -> None:
        self.cmd_pub.publish(Twist())

    def _drive_toward(self, goal_x: float, goal_y: float) -> bool:
        """Compute and publish Twist toward (goal_x, goal_y). Returns True when reached."""
        x, y, yaw = self.current_pose
        dx = goal_x - x
        dy = goal_y - y
        dist = math.hypot(dx, dy)

        if dist <= self.pos_tol:
            self._publish_stop()
            return True

        desired_yaw = math.atan2(dy, dx)
        heading_err = normalize_angle(desired_yaw - yaw)

        cmd = Twist()
        cmd.angular.z = clamp(self.kp_ang * heading_err, self.max_ang)

        # Rotate in place if heading error is large; otherwise drive and steer smoothly
        if abs(heading_err) < 0.35:
            cmd.linear.x = clamp(self.kp_lin * dist, self.max_lin)
        else:
            cmd.linear.x = 0.0

        self.cmd_pub.publish(cmd)
        return False

    def _control_loop(self) -> None:
        if self.state == MissionState.WAIT_FOR_ODOM:
            if self.current_pose is not None:
                self.state = MissionState.GO_TO_EXCAVATION
                self.get_logger().info('Odometry received. Moving to excavation destination.')
            return

        if self.state == MissionState.GO_TO_EXCAVATION:
            if self._drive_toward(*self.exc_stop):
                self.state = MissionState.PAUSE_AT_EXCAVATION
                self.pause_start_time = self.get_clock().now()
                self.get_logger().info(
                    f'Reached excavation stop pose. Pausing for {self.pause_sec:.1f} s.'
                )
            return

        if self.state == MissionState.PAUSE_AT_EXCAVATION:
            self._publish_stop()
            elapsed = (self.get_clock().now() - self.pause_start_time).nanoseconds / 1e9
            if elapsed >= self.pause_sec:
                self.state = MissionState.GO_TO_CONSTRUCTION
                self.get_logger().info('Pause complete. Moving to construction destination.')
            return

        if self.state == MissionState.GO_TO_CONSTRUCTION:
            if self._drive_toward(*self.con_stop):
                self.state = MissionState.DONE
                self.get_logger().info('Reached construction stop pose. Mission complete.')
            return

        if self.state == MissionState.DONE:
            self._publish_stop()

    def _make_marker(
        self,
        marker_id: int,
        x: float,
        y: float,
        rgba: tuple[float, float, float, float],
        scale: float,
        label: str,
    ) -> Marker:
        marker = Marker()
        marker.header.frame_id = self.odom_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'phase2_waypoints'
        marker.id = marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = 0.15
        marker.pose.orientation.w = 1.0
        marker.scale.x = scale
        marker.scale.y = scale
        marker.scale.z = scale
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = rgba
        marker.text = label
        return marker

    def _publish_visuals(self) -> None:
        now = self.get_clock().now().to_msg()
        markers = MarkerArray()
        markers.markers.append(
            self._make_marker(0, self.start_x, self.start_y, (0.2, 0.45, 0.9, 1.0), 0.25, 'start')
        )
        markers.markers.append(
            self._make_marker(1, self.exc_stop[0], self.exc_stop[1], (0.95, 0.55, 0.1, 1.0), 0.25, 'exc_stop')
        )
        markers.markers.append(
            self._make_marker(2, self.exc_target[0], self.exc_target[1], (0.95, 0.3, 0.0, 0.5), 0.35, 'exc_target')
        )
        markers.markers.append(
            self._make_marker(3, self.con_stop[0], self.con_stop[1], (0.2, 0.8, 0.35, 1.0), 0.25, 'con_stop')
        )
        markers.markers.append(
            self._make_marker(4, self.con_target[0], self.con_target[1], (0.1, 0.6, 0.2, 0.5), 0.35, 'con_target')
        )
        self.marker_pub.publish(markers)

        path = Path()
        path.header.frame_id = self.odom_frame
        path.header.stamp = now
        for px, py in [(self.start_x, self.start_y), self.exc_stop, self.con_stop]:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = px
            pose.pose.position.y = py
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
        self.path_pub.publish(path)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WaypointController()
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
