#!/usr/bin/env python3
"""2D costmap and rectangular inflation node for Phase 3."""

import json
from typing import List

from nav_msgs.msg import OccupancyGrid
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from caterpillar_phase3.costmap_astar import (
    CostmapConfig,
    GridMap,
    Hazard,
    InflationBox,
    build_costmaps,
    compute_inflation_margin,
    compute_robot_turning_radius,
)


class CostmapNode(Node):
    """Builds original and rectangular-inflated 2D OccupancyGrids from detections."""

    def __init__(self) -> None:
        super().__init__('costmap_node')

        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('detections_topic', '/dummy_detections')
        self.declare_parameter('original_costmap_topic', '/costmap/original')
        self.declare_parameter('inflated_costmap_topic', '/costmap/inflated')

        self.declare_parameter('arena_origin_x', -1.3)
        self.declare_parameter('arena_origin_y', -2.5)
        self.declare_parameter('arena_length_m', 9.0)
        self.declare_parameter('arena_width_m', 5.0)
        self.declare_parameter('resolution_m', 0.10)

        self.declare_parameter('robot_length_m', 1.20)
        self.declare_parameter('robot_width_m', 0.50)
        self.declare_parameter('safety_clearance_m', 0.10)
        self.declare_parameter('localization_detection_error_m', 0.05)
        self.declare_parameter('wall_clearance_m', 0.08)
        self.declare_parameter('treat_unknown_as_free_test_mode', True)

        self.frame_id = str(self.get_parameter('frame_id').value)
        det_topic = str(self.get_parameter('detections_topic').value)
        orig_topic = str(self.get_parameter('original_costmap_topic').value)
        inf_topic = str(self.get_parameter('inflated_costmap_topic').value)

        self.cfg = CostmapConfig(
            origin_x=float(self.get_parameter('arena_origin_x').value),
            origin_y=float(self.get_parameter('arena_origin_y').value),
            arena_length_m=float(self.get_parameter('arena_length_m').value),
            arena_width_m=float(self.get_parameter('arena_width_m').value),
            resolution_m=float(self.get_parameter('resolution_m').value),
            robot_length_m=float(self.get_parameter('robot_length_m').value),
            robot_width_m=float(self.get_parameter('robot_width_m').value),
            safety_clearance_m=float(self.get_parameter('safety_clearance_m').value),
            localization_detection_error_m=float(
                self.get_parameter('localization_detection_error_m').value
            ),
            wall_clearance_m=float(self.get_parameter('wall_clearance_m').value),
            treat_unknown_as_free_test_mode=bool(
                self.get_parameter('treat_unknown_as_free_test_mode').value
            ),
        )

        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.orig_pub = self.create_publisher(OccupancyGrid, orig_topic, latched_qos)
        self.inf_pub = self.create_publisher(OccupancyGrid, inf_topic, latched_qos)
        self.footprint_pub = self.create_publisher(
            MarkerArray, '/costmap/hazard_footprints', 10
        )
        self.inflation_pub = self.create_publisher(
            MarkerArray, '/costmap/inflation_boxes', 10
        )

        self.last_hazards_key = None
        self.det_sub = self.create_subscription(
            String, det_topic, self._detections_callback, 10
        )

        r_turn = compute_robot_turning_radius(self.cfg.robot_length_m, self.cfg.robot_width_m)
        margin = compute_inflation_margin(self.cfg)
        self.get_logger().info(
            f'CostmapNode initialized: turning_radius={r_turn:.3f} m, '
            f'total_inflation_margin={margin:.3f} m, '
            f'treat_unknown_as_free_test_mode={self.cfg.treat_unknown_as_free_test_mode}'
        )

    def _to_occupancy_grid(self, grid: GridMap, stamp) -> OccupancyGrid:
        msg = OccupancyGrid()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = stamp
        msg.info.resolution = grid.resolution
        msg.info.width = grid.width_cells
        msg.info.height = grid.height_cells
        msg.info.origin.position.x = grid.origin_x
        msg.info.origin.position.y = grid.origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.data
        return msg

    def _publish_markers(
        self, hazards: List[Hazard], boxes: List[InflationBox], stamp
    ) -> None:
        fp_markers = MarkerArray()
        for idx, h in enumerate(hazards):
            m = Marker()
            m.header.frame_id = self.frame_id
            m.header.stamp = stamp
            m.ns = f'{h.hazard_type}_footprints'
            m.id = idx
            m.type = Marker.CUBE if h.hazard_type == 'rock' else Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x = h.center_x
            m.pose.position.y = h.center_y
            m.pose.position.z = 0.05
            m.pose.orientation.w = 1.0
            m.scale.x = h.length
            m.scale.y = h.width
            m.scale.z = 0.10
            if h.hazard_type == 'rock':
                m.color.r, m.color.g, m.color.b, m.color.a = (0.85, 0.15, 0.15, 0.9)
            else:
                m.color.r, m.color.g, m.color.b, m.color.a = (0.45, 0.10, 0.65, 0.9)
            fp_markers.markers.append(m)
        self.footprint_pub.publish(fp_markers)

        box_markers = MarkerArray()
        for idx, b in enumerate(boxes):
            m = Marker()
            m.header.frame_id = self.frame_id
            m.header.stamp = stamp
            m.ns = 'inflation_boxes'
            m.id = idx
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = 0.5 * (b.min_x + b.max_x)
            m.pose.position.y = 0.5 * (b.min_y + b.max_y)
            m.pose.position.z = 0.02
            m.pose.orientation.w = 1.0
            m.scale.x = b.max_x - b.min_x
            m.scale.y = b.max_y - b.min_y
            m.scale.z = 0.02
            m.color.r, m.color.g, m.color.b, m.color.a = (1.0, 0.65, 0.0, 0.35)
            box_markers.markers.append(m)
        self.inflation_pub.publish(box_markers)

    def _detections_callback(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
            hazards = [
                Hazard(
                    hazard_id=d['id'],
                    hazard_type=d['type'],
                    center_x=float(d['center_x']),
                    center_y=float(d['center_y']),
                    length=float(d['length']),
                    width=float(d['width']),
                    frame_id=d.get('frame_id', self.frame_id),
                    stamp=str(d.get('stamp', '0.0')),
                )
                for d in payload.get('detections', [])
            ]
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            self.get_logger().error(f'Failed to parse detections: {exc}')
            return

        stamp = self.get_clock().now().to_msg()
        hazards_key = tuple(
            (h.hazard_id, h.hazard_type, h.center_x, h.center_y, h.length, h.width)
            for h in hazards
        )
        if hazards_key != self.last_hazards_key:
            self.last_hazards_key = hazards_key
            original_grid, inflated_grid, boxes = build_costmaps(hazards, self.cfg)
            self.orig_pub.publish(self._to_occupancy_grid(original_grid, stamp))
            self.inf_pub.publish(self._to_occupancy_grid(inflated_grid, stamp))
            self._publish_markers(hazards, boxes, stamp)
            self.get_logger().info(
                f'Updated costmaps for {len(hazards)} hazards.'
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CostmapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
