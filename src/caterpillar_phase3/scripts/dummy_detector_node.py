#!/usr/bin/env python3
"""Dummy rock and hole detector node for Phase 3 (replaces real perception)."""

import json
import subprocess
from typing import Dict, List

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def parse_hazard_spec(spec: str, frame_id: str, stamp_str: str) -> Dict:
    """Parse 'id,type,center_x,center_y,length,width' into a detection dict."""
    parts = [p.strip() for p in spec.split(',')]
    if len(parts) != 6:
        raise ValueError(f'Invalid hazard spec "{spec}"; expected 6 comma-separated fields.')
    return {
        'id': parts[0],
        'type': parts[1],
        'center_x': float(parts[2]),
        'center_y': float(parts[3]),
        'length': float(parts[4]),
        'width': float(parts[5]),
        'frame_id': frame_id,
        'stamp': stamp_str,
        'is_dummy': True,
    }


class DummyDetectorNode(Node):
    """Publishes predefined dummy rock and hole detections (not real camera data)."""

    def __init__(self) -> None:
        super().__init__('dummy_detector_node')

        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('publish_rate_hz', 2.0)
        self.declare_parameter('detections_topic', '/dummy_detections')
        self.declare_parameter('initial_hazards', [''])
        self.declare_parameter('enable_demo_hazard', True)
        self.declare_parameter('demo_hazard_delay_sec', 8.0)
        self.declare_parameter('demo_hazard_spec', 'rock_demo_4,rock,3.0,0.4,0.45,0.45')
        self.declare_parameter('spawn_demo_in_gazebo', True)
        self.declare_parameter('gazebo_spawn_offset_x', -3.2)
        self.declare_parameter('gazebo_spawn_offset_y', 0.0)

        self.frame_id = str(self.get_parameter('frame_id').value)
        rate_hz = float(self.get_parameter('publish_rate_hz').value)
        topic = str(self.get_parameter('detections_topic').value)

        raw_specs: List[str] = list(self.get_parameter('initial_hazards').value)
        self.hazard_specs = [s for s in raw_specs if s.strip()]

        self.enable_demo = bool(self.get_parameter('enable_demo_hazard').value)
        self.demo_delay_sec = float(self.get_parameter('demo_hazard_delay_sec').value)
        self.demo_spec = str(self.get_parameter('demo_hazard_spec').value)
        self.spawn_demo_gz = bool(self.get_parameter('spawn_demo_in_gazebo').value)
        self.gz_offset_x = float(self.get_parameter('gazebo_spawn_offset_x').value)
        self.gz_offset_y = float(self.get_parameter('gazebo_spawn_offset_y').value)

        self.demo_added = False
        self.start_time = None

        self.pub = self.create_publisher(String, topic, 10)
        self.timer = self.create_timer(1.0 / rate_hz, self._on_timer)

        self.get_logger().info(
            f'DummyDetectorNode started (DUMMY detections, not real camera). '
            f'Loaded {len(self.hazard_specs)} initial hazards on {topic}.'
        )

    def _spawn_demo_rock_in_gazebo(self, det: Dict) -> None:
        """Spawn the dynamic demo rock into Gazebo so scene matches dummy data."""
        gx = det['center_x'] + self.gz_offset_x
        gy = det['center_y'] + self.gz_offset_y
        gz_z = 0.175
        sdf_xml = (
            f'<sdf version="1.8"><model name="{det["id"]}"><static>true</static>'
            f'<link name="link">'
            f'<collision name="col"><geometry><box><size>{det["length"]} {det["width"]} 0.35</size></box></geometry></collision>'
            f'<visual name="vis"><geometry><box><size>{det["length"]} {det["width"]} 0.35</size></box></geometry>'
            f'<material><ambient>0.7 0.2 0.2 1</ambient><diffuse>0.7 0.2 0.2 1</diffuse></material></visual>'
            f'</link></model></sdf>'
        )
        cmd = [
            'ros2', 'run', 'ros_gz_sim', 'create',
            '-string', sdf_xml,
            '-name', det['id'],
            '-x', str(gx),
            '-y', str(gy),
            '-z', str(gz_z),
        ]
        try:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.get_logger().info(
                f'Spawned demo hazard "{det["id"]}" in Gazebo at ({gx:.2f}, {gy:.2f}).'
            )
        except OSError as exc:
            self.get_logger().warn(f'Could not spawn demo hazard in Gazebo: {exc}')

    def _on_timer(self) -> None:
        now = self.get_clock().now()
        if now.nanoseconds == 0:
            return
        if self.start_time is None:
            self.start_time = now

        if self.enable_demo and not self.demo_added:
            elapsed = (now - self.start_time).nanoseconds / 1e9
            if elapsed >= self.demo_delay_sec:
                self.hazard_specs.append(self.demo_spec)
                self.demo_added = True
                demo_det = parse_hazard_spec(self.demo_spec, self.frame_id, f'{now.nanoseconds / 1e9:.3f}')
                self.get_logger().warn(
                    f'DEMO: Added new dummy hazard "{demo_det["id"]}" at '
                    f'({demo_det["center_x"]:.2f}, {demo_det["center_y"]:.2f}) in {self.frame_id}.'
                )
                if self.spawn_demo_gz:
                    self._spawn_demo_rock_in_gazebo(demo_det)

        stamp_sec = now.nanoseconds / 1e9
        stamp_str = f'{stamp_sec:.3f}'
        detections = [parse_hazard_spec(s, self.frame_id, stamp_str) for s in self.hazard_specs]

        payload = {
            'is_dummy': True,
            'note': 'DUMMY DETECTIONS - NOT REAL CAMERA MEASUREMENTS',
            'header': {
                'frame_id': self.frame_id,
                'stamp_sec': stamp_sec,
            },
            'detections': detections,
        }
        msg = String()
        msg.data = json.dumps(payload)
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DummyDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
