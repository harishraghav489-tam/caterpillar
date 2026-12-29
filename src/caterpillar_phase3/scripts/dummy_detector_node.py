#!/usr/bin/env python3
"""Dummy front-camera perception node (90 deg FOV, 3.0 m range, 15 Hz) + FOV marker."""

import json
import math
import os
import subprocess
from typing import List, Optional, Tuple

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import tf2_ros
from visualization_msgs.msg import Marker

from caterpillar_phase3.arena_generator import get_hazards_for_mode, load_arena_config
from caterpillar_phase3.perception_memory import (
    SimHazardTruth,
    simulate_front_camera_detections,
)


def yaw_from_q(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class DummyDetectorNode(Node):
    """Simulates front-camera ArUco/hazard detections in camera_optical_frame."""

    def __init__(self) -> None:
        super().__init__('dummy_detector_node')

        default_arena = os.path.join(
            get_package_share_directory('caterpillar_phase3'), 'config', 'arena.yaml'
        )
        self.declare_parameter('arena_yaml', default_arena)
        self.declare_parameter('perception_mode', 'dummy')  # 'dummy' or 'real'
        self.declare_parameter('detection_mode', 'DYNAMIC_DETECTION_MODE')  # FULL_MAP_MODE | DYNAMIC_DETECTION_MODE
        self.declare_parameter('detections_topic', '/perception/detections')
        self.declare_parameter('dummy_detections_topic', '/dummy/detections')
        self.declare_parameter('detection_range', 3.0)
        self.declare_parameter('horizontal_fov_deg', 90.0)
        self.declare_parameter('minimum_detection_range', 0.15)
        self.declare_parameter('detection_frequency', 15.0)
        self.declare_parameter('camera_frame', 'camera_link')
        self.declare_parameter('optical_frame', 'camera_optical_frame')
        self.declare_parameter('enable_demo_hazard', False)
        self.declare_parameter('demo_hazard_delay_sec', 10.0)
        self.declare_parameter('demo_hazard_spec', 'R_dyn_1,rock,4.0,-1.5,0.35,0.35')
        self.declare_parameter('spawn_demo_in_gazebo', True)
        self.declare_parameter('use_dummy_obstacles', True)

        self.mode_type = str(self.get_parameter('perception_mode').value).lower()
        self.detection_mode = str(self.get_parameter('detection_mode').value).upper()
        self.det_topic = str(self.get_parameter('detections_topic').value)
        self.dummy_det_topic = str(self.get_parameter('dummy_detections_topic').value)
        self.det_range = float(self.get_parameter('detection_range').value)
        self.hfov_deg = float(self.get_parameter('horizontal_fov_deg').value)
        self.min_range = float(self.get_parameter('minimum_detection_range').value)
        freq = float(self.get_parameter('detection_frequency').value)
        self.cam_frame = str(self.get_parameter('camera_frame').value)
        self.opt_frame = str(self.get_parameter('optical_frame').value)

        cfg = load_arena_config(str(self.get_parameter('arena_yaml').value))
        self.arena_mode = str(cfg.get('mode', 'REFERENCE')).upper()
        use_dummy = bool(self.get_parameter('use_dummy_obstacles').value)
        if use_dummy:
            rocks, craters = get_hazards_for_mode(cfg)
        else:
            rocks, craters = [], []

        self.truth_hazards: List[SimHazardTruth] = [
            SimHazardTruth(str(r['id']), 'rock', float(r['x']), float(r['y']), float(r['diameter']), float(r['diameter']))
            for r in rocks
        ] + [
            SimHazardTruth(str(c['id']), 'crater', float(c['x']), float(c['y']), float(c['diameter']), float(c['diameter']))
            for c in craters
        ]

        self.enable_demo = bool(self.get_parameter('enable_demo_hazard').value) or (self.arena_mode == 'DYNAMIC')
        self.demo_delay = float(self.get_parameter('demo_hazard_delay_sec').value)
        self.demo_spec = str(self.get_parameter('demo_hazard_spec').value)
        self.spawn_gz = bool(self.get_parameter('spawn_demo_in_gazebo').value)
        self.demo_added = False
        self.start_time = None
        self.last_logged_ids = set()

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.fallback_pose: Optional[Tuple[float, float, float]] = None

        self.pub = self.create_publisher(String, self.det_topic, 10)
        self.dummy_pub = self.create_publisher(String, self.dummy_det_topic, 10) if self.dummy_det_topic != self.det_topic else None
        self.fov_pub = self.create_publisher(Marker, '/perception/camera_fov_marker', 10)
        self.odom_sub = self.create_subscription(Odometry, '/odometry/filtered', self._odom_cb, 10)
        self.timer = self.create_timer(1.0 / freq, self._on_timer)

        self.get_logger().info(
            f'[DETECTION] DummyDetectorNode started (mode={self.mode_type}, detection_mode={self.detection_mode}, range={self.det_range}m, fov={self.hfov_deg}deg, freq={freq}Hz).'
        )

    def _odom_cb(self, msg: Odometry) -> None:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = yaw_from_q(q.x, q.y, q.z, q.w)
        self.fallback_pose = (p.x + 1.0 + 0.60 * math.cos(yaw), p.y - 1.0 + 0.60 * math.sin(yaw), yaw)

    def _get_camera_map_pose(self) -> Optional[Tuple[float, float, float, float]]:
        try:
            tf = self.tf_buffer.lookup_transform('map', self.cam_frame, rclpy.time.Time())
            q = tf.transform.rotation
            t_sec = tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9
            return (tf.transform.translation.x, tf.transform.translation.y, yaw_from_q(q.x, q.y, q.z, q.w), t_sec)
        except Exception:
            if self.fallback_pose is None:
                return None
            return (*self.fallback_pose, self.get_clock().now().nanoseconds / 1e9)

    def _spawn_in_gazebo(self, h: SimHazardTruth) -> None:
        sdf = (
            f'<sdf version="1.8"><model name="{h.hazard_id}"><static>true</static>'
            f'<link name="link"><collision name="c"><geometry><cylinder><radius>{h.length/2:.3f}</radius><length>0.30</length></cylinder></geometry></collision>'
            f'<visual name="v"><geometry><cylinder><radius>{h.length/2:.3f}</radius><length>0.30</length></cylinder></geometry>'
            f'<material><ambient>0.7 0.2 0.2 1</ambient><diffuse>0.7 0.2 0.2 1</diffuse></material></visual></link></model></sdf>'
        )
        try:
            subprocess.Popen(
                ['ros2', 'run', 'ros_gz_sim', 'create', '-string', sdf, '-name', h.hazard_id,
                 '-x', str(h.x), '-y', str(h.y), '-z', '0.15'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass

    def _publish_fov_marker(self, stamp) -> None:
        m = Marker()
        m.header.frame_id = self.cam_frame
        m.header.stamp = stamp
        m.ns = 'camera_fov'
        m.id = 0
        m.type = Marker.TRIANGLE_LIST
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 1.0
        m.color.r, m.color.g, m.color.b, m.color.a = (0.1, 0.9, 0.2, 0.22)  # Transparent green

        half = math.radians(self.hfov_deg) / 2.0
        steps = 12
        origin = Point(x=0.0, y=0.0, z=0.02)
        for i in range(steps):
            a0 = -half + (2.0 * half) * (i / steps)
            a1 = -half + (2.0 * half) * ((i + 1) / steps)
            p0 = Point(x=self.det_range * math.cos(a0), y=self.det_range * math.sin(a0), z=0.02)
            p1 = Point(x=self.det_range * math.cos(a1), y=self.det_range * math.sin(a1), z=0.02)
            m.points.extend([origin, p0, p1])
        self.fov_pub.publish(m)

    def _on_timer(self) -> None:
        if self.mode_type == 'real':
            return
        now = self.get_clock().now()
        if now.nanoseconds == 0:
            return
        if self.start_time is None:
            self.start_time = now

        if self.enable_demo and not self.demo_added and ((now - self.start_time).nanoseconds / 1e9 >= self.demo_delay):
            parts = [p.strip() for p in self.demo_spec.split(',')]
            h = SimHazardTruth(parts[0], parts[1], float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
            self.truth_hazards.append(h)
            self.demo_added = True
            if self.spawn_gz:
                self._spawn_in_gazebo(h)
            self.get_logger().warn(f'[DETECTION] Dynamic hazard {h.hazard_id} revealed at ({h.x:.2f}, {h.y:.2f})')

        stamp_msg = now.to_msg()
        self._publish_fov_marker(stamp_msg)

        cam_info = self._get_camera_map_pose()
        if cam_info is None:
            return
        cam_pose = (cam_info[0], cam_info[1], cam_info[2])
        stamp_sec = cam_info[3] if cam_info[3] > 0.0 else (now.nanoseconds / 1e9)
        if self.detection_mode == 'FULL_MAP_MODE':
            obs = simulate_front_camera_detections(
                cam_pose, self.truth_hazards, stamp_sec,
                detection_range=100.0, horizontal_fov_deg=360.0, min_range=0.0,
            )
        else:
            obs = simulate_front_camera_detections(
                cam_pose, self.truth_hazards, stamp_sec,
                detection_range=self.det_range, horizontal_fov_deg=self.hfov_deg, min_range=self.min_range,
            )

        for d in obs:
            if d.hazard_id not in self.last_logged_ids:
                self.last_logged_ids.add(d.hazard_id)
                self.get_logger().info(
                    f'[DETECTION] {d.hazard_type.capitalize()} {d.hazard_id} detected ahead | Distance: {d.distance_m:.2f} m'
                )

        payload = {
            'is_dummy': True,
            'header': {'frame_id': self.opt_frame, 'stamp_sec': stamp_sec},
            'detections': [
                {
                    'id': d.hazard_id,
                    'type': d.hazard_type,
                    'category': d.hazard_type.upper(),
                    'rel_x': d.rel_x,
                    'rel_y': d.rel_y,
                    'optical_x': d.optical_x,
                    'optical_y': d.optical_y,
                    'optical_z': d.optical_z,
                    'distance': d.distance_m,
                    'bearing': d.bearing_rad,
                    'length': d.length,
                    'width': d.width,
                    'confidence': d.confidence,
                    'timestamp': d.stamp_sec,
                    'frame_id': d.frame_id,
                    'is_dummy': True,
                }
                for d in obs
            ],
        }
        msg = String()
        msg.data = json.dumps(payload)
        self.pub.publish(msg)
        if self.dummy_pub is not None:
            self.dummy_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DummyDetectorNode()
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
