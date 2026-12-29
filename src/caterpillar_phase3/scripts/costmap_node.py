#!/usr/bin/env python3
"""10 Hz dynamic costmap node with tf2 optical->map transforms & persistent memory."""

import json
import math
import os
from typing import List, Tuple

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import OccupancyGrid
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray

from caterpillar_phase3.arena_generator import load_arena_config
from caterpillar_phase3.costmap_astar import (
    CostmapConfig,
    GridMap,
    Hazard,
    InflationBox,
    build_costmap_layers,
)
from caterpillar_phase3.perception_memory import ObstacleMemory, optical_to_base_link_xy


class CostmapNode(Node):
    """Transforms /perception/detections via tf2, updates ObstacleMemory, publishes 10 Hz costmaps."""

    def __init__(self) -> None:
        super().__init__('costmap_node')

        default_arena = os.path.join(
            get_package_share_directory('caterpillar_phase3'), 'config', 'arena.yaml'
        )
        self.declare_parameter('arena_yaml', default_arena)
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('detections_topic', '/perception/detections')
        self.declare_parameter('update_rate_hz', 10.0)
        self.declare_parameter('association_radius_m', 0.45)

        arena_cfg = load_arena_config(str(self.get_parameter('arena_yaml').value))
        self.arena_cfg = arena_cfg
        self.frame_id = str(self.get_parameter('frame_id').value)
        det_topic = str(self.get_parameter('detections_topic').value)
        rate_hz = float(self.get_parameter('update_rate_hz').value)
        assoc_r = float(self.get_parameter('association_radius_m').value)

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
            treat_unknown_as_free_test_mode=bool(arena_cfg.get('treat_unknown_as_free_sim_mode', True)),
        )

        self.memory = ObstacleMemory(association_radius_m=assoc_r)
        self.failed_penalties: List[dict] = []
        self.dirty = True
        self.cached_layers = build_costmap_layers([], self.cfg)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.raw_pub = self.create_publisher(OccupancyGrid, '/raw_costmap', latched)
        self.inf_pub = self.create_publisher(OccupancyGrid, '/inflated_costmap', latched)
        self.nav_pub = self.create_publisher(OccupancyGrid, '/navigation_costmap', latched)
        self.map_pub = self.create_publisher(OccupancyGrid, '/map', latched)
        self.costmap_pub = self.create_publisher(OccupancyGrid, '/costmap', latched)
        self.inf_layer_pub = self.create_publisher(OccupancyGrid, '/inflation_layer', latched)
        self.footprint_pub = self.create_publisher(MarkerArray, '/costmap/hazard_footprints', 10)
        self.rock_marker_pub = self.create_publisher(MarkerArray, '/obstacle_markers', 10)
        self.crater_marker_pub = self.create_publisher(MarkerArray, '/crater_markers', 10)
        self.inflation_pub = self.create_publisher(MarkerArray, '/costmap/inflation_boxes', 10)
        self.arena_zones_pub = self.create_publisher(MarkerArray, '/arena_zone_markers', 10)
        self.dist_pub = self.create_publisher(String, '/perception/obstacle_distances', 10)

        self.det_sub = self.create_subscription(String, det_topic, self._detections_cb, 10)
        self.failed_sub = self.create_subscription(String, '/recovery/failed_approach', self._failed_cb, 10)
        self.refresh_sub = self.create_subscription(String, '/recovery/refresh_request', self._refresh_cb, 10)
        self.timer = self.create_timer(1.0 / rate_hz, self._on_timer)
        self.get_logger().info(f'[MAPPING] CostmapNode active at {rate_hz:.1f} Hz.')

    def _transform_to_map(self, det: dict, frame_id: str, stamp_sec: float) -> Tuple[float, float]:
        """Transform optical/camera detection into map frame using tf2."""
        sec = int(stamp_sec)
        nsec = int((stamp_sec - sec) * 1e9)
        t_stamp = rclpy.time.Time(seconds=sec, nanoseconds=nsec)
        try:
            tf = self.tf_buffer.lookup_transform(
                self.frame_id, frame_id, t_stamp, timeout=Duration(seconds=0.05)
            )
        except Exception:
            try:
                tf = self.tf_buffer.lookup_transform(self.frame_id, frame_id, rclpy.time.Time())
            except Exception as exc:
                self.get_logger().warn(f'[MAPPING] tf2 lookup {self.frame_id}<-{frame_id} failed: {exc}', throttle_duration_sec=2.0)
                raise

        if 'optical_x' in det or 'optical_z' in det:
            ox = float(det.get('optical_x', 0.0))
            oy = float(det.get('optical_y', 0.0))
            oz = float(det.get('optical_z', 0.0))
        elif 'rel_x' in det or 'rel_y' in det:
            ox = -float(det.get('rel_y', 0.0))
            oy = 0.0
            oz = float(det.get('rel_x', 0.0))
        elif 'distance' in det:
            dist = float(det['distance'])
            bearing = float(det['bearing']) if 'bearing' in det else math.radians(float(det.get('bearing_deg', 0.0)))
            ox = -(dist * math.sin(bearing))
            oy = 0.0
            oz = dist * math.cos(bearing)
        else:
            raise ValueError('Detection missing optical_x/z, rel_x/y, or distance')

        # Apply quaternion rotation + translation from tf2 TransformStamped
        q = tf.transform.rotation
        tr = tf.transform.translation
        # Rotate (ox, oy, oz) by quaternion q
        qx, qy, qz, qw = q.x, q.y, q.z, q.w
        tx = 2.0 * (qy * oz - qz * oy)
        ty = 2.0 * (qz * ox - qx * oz)
        tz = 2.0 * (qx * oy - qy * ox)
        rx = ox + qw * tx + (qy * tz - qz * ty)
        ry = oy + qw * ty + (qz * tx - qx * tz)
        return tr.x + rx, tr.y + ry

    def _detections_cb(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
            detections = payload.get('detections', [])
            hdr = payload.get('header', {})
            frame_id = str(hdr.get('frame_id', 'camera_optical_frame'))
            stamp_sec = float(hdr.get('stamp_sec', self.get_clock().now().nanoseconds / 1e9))
        except (ValueError, json.JSONDecodeError):
            return

        dist_summary = []
        for d in detections:
            d_frame = str(d.get('frame_id', frame_id))
            d_stamp = float(d.get('timestamp', stamp_sec))
            if 'distance' in d:
                dist_val = float(d['distance'])
                if dist_val <= 0.0 or dist_val > 5.0:
                    continue
            try:
                mx, my = self._transform_to_map(d, d_frame, d_stamp)
            except Exception:
                continue

            hid, is_new = self.memory.update(
                hazard_type=str(d['type']),
                map_x=mx,
                map_y=my,
                length=float(d['length']),
                width=float(d['width']),
                confidence=float(d.get('confidence', 0.9)),
                stamp_sec=d_stamp,
                preferred_id=str(d.get('id', '')),
            )
            if 'distance' in d:
                dist_summary.append({'id': hid, 'type': str(d['type']), 'distance_m': round(float(d['distance']), 3)})
            if is_new:
                self.dirty = True
                d_txt = f" | dist={float(d['distance']):.2f}m" if 'distance' in d else ''
                self.get_logger().info(f'[MAPPING] Obstacle {hid} added to costmap at ({mx:.2f}, {my:.2f}){d_txt}')
        if dist_summary:
            dmsg = String()
            dmsg.data = json.dumps({'stamp_sec': stamp_sec, 'obstacles': dist_summary})
            self.dist_pub.publish(dmsg)

    def _to_msg(self, grid: GridMap, stamp) -> OccupancyGrid:
        msg = OccupancyGrid()
        msg.header.frame_id, msg.header.stamp = self.frame_id, stamp
        msg.info.resolution = grid.resolution
        msg.info.width, msg.info.height = grid.width_cells, grid.height_cells
        msg.info.origin.position.x, msg.info.origin.position.y = grid.origin_x, grid.origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.data
        return msg

    def _publish_markers(self, hazards: List[Hazard], boxes: List[InflationBox], stamp) -> None:
        fp = MarkerArray()
        rocks = MarkerArray()
        craters = MarkerArray()
        for idx, h in enumerate(hazards):
            m = Marker()
            m.header.frame_id, m.header.stamp = self.frame_id, stamp
            m.ns, m.id, m.type, m.action = f'{h.hazard_type}_fp', idx, Marker.CUBE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = h.center_x, h.center_y, 0.08
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = h.length, h.width, 0.16
            if h.hazard_type == 'rock':
                m.color.r, m.color.g, m.color.b, m.color.a = (0.15, 0.45, 0.95, 0.95)  # Blue
                rocks.markers.append(m)
            else:
                m.color.r, m.color.g, m.color.b, m.color.a = (0.90, 0.15, 0.15, 0.95)  # Red crater
                craters.markers.append(m)
            fp.markers.append(m)
        self.footprint_pub.publish(fp)
        self.rock_marker_pub.publish(rocks)
        self.crater_marker_pub.publish(craters)

        bx = MarkerArray()
        for idx, b in enumerate(boxes):
            m = Marker()
            m.header.frame_id, m.header.stamp = self.frame_id, stamp
            m.ns, m.id, m.type, m.action = 'inflation_boxes', idx, Marker.CUBE, Marker.ADD
            m.pose.position.x = 0.5 * (b.min_x + b.max_x)
            m.pose.position.y = 0.5 * (b.min_y + b.max_y)
            m.pose.position.z = 0.02
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = b.max_x - b.min_x, b.max_y - b.min_y, 0.02
            m.color.r, m.color.g, m.color.b, m.color.a = (1.0, 0.65, 0.0, 0.35)  # Orange
            bx.markers.append(m)
        self.inflation_pub.publish(bx)

    def _failed_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            now_s = self.get_clock().now().nanoseconds / 1e9
            self.failed_penalties.append({
                'x': float(data['x']),
                'y': float(data['y']),
                'radius': float(data.get('radius', 0.45)),
                'penalty': int(data.get('penalty', 45)),
                'expires_at': now_s + float(data.get('ttl', 30.0)),
            })
            self.dirty = True
        except (ValueError, KeyError, json.JSONDecodeError):
            pass

    def _refresh_cb(self, _msg: String) -> None:
        self.dirty = True

    def _apply_failed_penalties(self, nav_grid: GridMap, now_s: float) -> None:
        active = [p for p in self.failed_penalties if p['expires_at'] > now_s]
        if len(active) != len(self.failed_penalties):
            self.failed_penalties = active
            self.dirty = True
        for p in active:
            r = p['radius']
            pen = max(1, min(99, p['penalty']))
            gx0, gy0 = nav_grid.world_to_grid(p['x'] - r, p['y'] - r)
            gx1, gy1 = nav_grid.world_to_grid(p['x'] + r, p['y'] + r)
            for gy in range(max(0, gy0), min(nav_grid.height_cells, gy1 + 1)):
                for gx in range(max(0, gx0), min(nav_grid.width_cells, gx1 + 1)):
                    cur = nav_grid.get(gx, gy)
                    if 0 <= cur < 100:
                        wx, wy = nav_grid.grid_to_world(gx, gy)
                        if math.hypot(wx - p['x'], wy - p['y']) <= r and pen > cur:
                            nav_grid.set(gx, gy, pen)

    def _on_timer(self) -> None:
        now_s = self.get_clock().now().nanoseconds / 1e9
        if any(p['expires_at'] <= now_s for p in self.failed_penalties):
            self.dirty = True
        hazards = [
            Hazard(p.hazard_id, p.hazard_type, p.center_x, p.center_y, p.length, p.width)
            for p in self.memory.all_hazards()
        ]
        if self.dirty:
            self.cached_layers = build_costmap_layers(
                hazards, self.cfg, excavated_zones=self.memory.excavated_holes
            )
            self._apply_failed_penalties(self.cached_layers.navigation_costmap, now_s)
            self.dirty = False

        stamp = self.get_clock().now().to_msg()
        raw_msg = self._to_msg(self.cached_layers.obstacle_map, stamp)
        inf_msg = self._to_msg(self.cached_layers.inflated_costmap, stamp)
        nav_msg = self._to_msg(self.cached_layers.navigation_costmap, stamp)
        self.raw_pub.publish(raw_msg)
        self.inf_pub.publish(inf_msg)
        self.nav_pub.publish(nav_msg)
        self.map_pub.publish(raw_msg)
        self.costmap_pub.publish(nav_msg)
        self.inf_layer_pub.publish(inf_msg)
        self._publish_markers(hazards, self.cached_layers.inflation_boxes, stamp)
        self._publish_arena_zones(stamp)

    def _publish_arena_zones(self, stamp) -> None:
        arr = MarkerArray()
        zones = [
            ('starting_zone', self.arena_cfg['starting_zone'], (0.35, 0.85, 0.35, 0.35), 0.004),
            ('construction_zone', self.arena_cfg['construction_zone'], (0.30, 0.65, 0.95, 0.35), 0.004),
            ('excavation_zone', self.arena_cfg['excavation_zone'], (0.95, 0.45, 0.65, 0.35), 0.004),
        ]
        mid = 0
        for name, z, rgba, z_pos in zones:
            m = Marker()
            m.header.frame_id, m.header.stamp = self.frame_id, stamp
            m.ns, m.id, m.type, m.action = 'arena_zones', mid, Marker.CUBE, Marker.ADD
            mid += 1
            m.pose.position.x = 0.5 * (float(z['x_min']) + float(z['x_max']))
            m.pose.position.y = 0.5 * (float(z['y_min']) + float(z['y_max']))
            m.pose.position.z = z_pos
            m.pose.orientation.w = 1.0
            m.scale.x = float(z['x_max']) - float(z['x_min'])
            m.scale.y = float(z['y_max']) - float(z['y_min'])
            m.scale.z = 0.008
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            arr.markers.append(m)

        berm = self.arena_cfg['berm']
        bm = Marker()
        bm.header.frame_id, bm.header.stamp = self.frame_id, stamp
        bm.ns, bm.id, bm.type, bm.action = 'arena_zones', mid, Marker.CUBE, Marker.ADD
        mid += 1
        bm.pose.position.x, bm.pose.position.y, bm.pose.position.z = float(berm['x']), float(berm['y']), 0.01
        bm.pose.orientation.w = 1.0
        bm.scale.x, bm.scale.y, bm.scale.z = float(berm['length']), float(berm['width']), 0.012
        bm.color.r, bm.color.g, bm.color.b, bm.color.a = (0.95, 0.95, 0.95, 0.65)
        arr.markers.append(bm)

        # Arena outer boundary walls (9 m x 5 m)
        ar = self.arena_cfg['arena']
        L, W = float(ar['length']), float(ar['width'])
        walls = [
            (L / 2.0, 0.03, L, 0.06),
            (L / 2.0, -W - 0.03, L, 0.06),
            (-0.03, -W / 2.0, 0.06, W),
            (L + 0.03, -W / 2.0, 0.06, W),
        ]
        for wx, wy, sx, sy in walls:
            wm = Marker()
            wm.header.frame_id, wm.header.stamp = self.frame_id, stamp
            wm.ns, wm.id, wm.type, wm.action = 'arena_walls', mid, Marker.CUBE, Marker.ADD
            mid += 1
            wm.pose.position.x, wm.pose.position.y, wm.pose.position.z = wx, wy, 0.12
            wm.pose.orientation.w = 1.0
            wm.scale.x, wm.scale.y, wm.scale.z = sx, sy, 0.24
            wm.color.r, wm.color.g, wm.color.b, wm.color.a = (0.75, 0.65, 0.50, 0.85)
            arr.markers.append(wm)

        self.arena_zones_pub.publish(arr)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CostmapNode()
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
