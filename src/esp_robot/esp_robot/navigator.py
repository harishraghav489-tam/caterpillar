"""Waypoint navigation inside a known arena. Obstacles must be listed: no sensors."""
import json
import math
import time

import rclpy
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, Empty, String
from std_srvs.srv import Trigger

from .motion import limit_turn
from .planner import LENGTH, Arena, Follower, clear_ahead, parse_points, plan


class Navigator(Node):
    def __init__(self):
        super().__init__('esp_navigator')

        def p(name, default):
            return self.declare_parameter(name, default).value

        self.start = p('start', '0.8, 0.8, 0')          # x, y, heading in degrees
        self.waypoints = parse_points(p('waypoints', '7.5,1.0; 7.5,4.0; 1.2,4.0'), 2)
        self.fixed = parse_points(p('obstacles', ''), 3)
        self.arena = Arena(p('arena_length', 9.0), p('arena_width', 5.0), self.fixed,
                           p('margin', 0.1))
        self.speed = p('speed', 0.2)
        self.radius = p('turn_radius', 1.3)
        self.min_radius = p('min_turn_radius', 0.8)
        self.max_retries = p('retries', 5)
        (sx, sy, deg), = parse_points(self.start, 3)
        self.origin = (sx, sy, math.radians(deg))
        self.pose, self.pose_time = None, 0.0
        self.active, self.follower, self.index, self.retries = False, None, 0, 0
        self.wait_until, self.last_v = 0.0, 0.0
        self.path, self.text = [], 'idle'

        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.state_pub = self.create_publisher(String, 'nav/state', 10)
        self.map_pub = self.create_publisher(String, 'nav/map', 10)
        self.create_subscription(Odometry, 'odometry/filtered', self.on_odom, 10)
        self.create_subscription(Bool, 'esp/estop', lambda m: m.data and self.finish('E-stop'), 10)
        self.create_subscription(Empty, 'esp/halt', lambda _m: self.active and self.finish('stopped by operator'), 10)
        self.create_subscription(Empty, 'esp/stall', lambda _m: self.on_stall(), 10)
        self.create_subscription(Point, 'nav/add_obstacle', self.on_add, 10)
        self.create_subscription(Empty, 'nav/clear_obstacles', lambda _m: self.on_clear(), 10)
        for name, fn in (('nav/start', self.on_start), ('nav/preview', self.on_preview),
                         ('nav/cancel', self.on_cancel)):
            self.create_service(Trigger, name, fn)
        self.create_timer(0.1, self.tick)
        self.create_timer(0.5, self.publish_map)

    # ---------------- inputs ----------------
    def on_odom(self, m):
        q, p = m.pose.pose.orientation, m.pose.pose.position
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        # odom zero (launch or Reset odom) is the configured start pose in the arena
        x0, y0, a = self.origin
        self.pose = (x0 + p.x * math.cos(a) - p.y * math.sin(a),
                     y0 + p.x * math.sin(a) + p.y * math.cos(a), a + yaw)
        self.pose_time = time.monotonic()

    def on_add(self, m):
        if all(map(math.isfinite, (m.x, m.y, m.z))) and 0 < m.z < 3:
            self.arena.obstacles.append((m.x, m.y, m.z))
            self.follower = None                              # plan again

    def on_clear(self):
        self.arena.obstacles = list(self.fixed)
        self.follower, self.path = None, []

    def ready(self):
        if not self.pose or time.monotonic() - self.pose_time > 0.5:
            return 'no /odometry/filtered, is the EKF running?'
        if not self.waypoints:
            return 'no waypoints'
        if not self.arena.free(*self.pose, 0.0):
            return 'robot is outside the arena or touching an obstacle'
        return ''

    def on_start(self, _req, res):
        problem = self.ready()
        if not problem:
            self.active, self.follower, self.index, self.retries = True, None, 0, 0
            self.text = 'planning'
        res.success, res.message = not problem, problem or f'route started, {len(self.waypoints)} points'
        return res

    def on_preview(self, _req, res):
        """Plan every leg and show it, without moving."""
        if self.active:
            res.success, res.message = False, 'cancel the running route first'
            return res
        problem = self.ready()
        pose, whole = self.pose, []
        for i, goal in enumerate(self.waypoints if not problem else []):
            leg = plan(self.arena, pose, goal, self.radius)
            if not leg:
                problem = f'no safe path to point {i + 1}'
                break
            whole += leg
            pose = leg[-1][:3]
        self.path = whole
        res.success, res.message = not problem, problem or 'path shown on the map'
        return res

    def on_cancel(self, _req, res):
        self.finish('cancelled')
        res.success, res.message = True, 'route cancelled'
        return res

    # ---------------- driving ----------------
    def drive(self, v, w):
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.last_v = v
        self.cmd_pub.publish(m)

    def finish(self, why):
        if self.active:
            self.active, self.follower, self.text = False, None, why
            self.drive(0.0, 0.0)

    def replan(self, why, pause=0.5):
        self.follower = None
        self.retries += 1
        self.text = why
        self.wait_until = time.monotonic() + pause
        self.drive(0.0, 0.0)
        if self.retries > self.max_retries:
            self.finish(f'ABORTED: {why}')

    def on_stall(self):
        if not (self.active and self.pose):
            return
        # treat whatever stopped us as an obstacle just ahead of the direction of travel
        x, y, a = self.pose
        if self.last_v < 0:
            a += math.pi
        d = LENGTH / 2 + 0.25
        self.arena.obstacles.append((x + d * math.cos(a), y + d * math.sin(a), 0.2))
        self.replan('stuck, planning around it', 1.5)   # driver ignores motion for 1 s

    def tick(self):
        if self.active:
            now = time.monotonic()
            if now - self.pose_time > 0.5:
                self.finish('ABORTED: odometry lost')
            elif now >= self.wait_until:
                self.follow()
        self.state_pub.publish(String(data=self.text))

    def follow(self):
        goal = self.waypoints[self.index]
        if not self.follower:
            self.drive(0.0, 0.0)
            path = plan(self.arena, self.pose, goal, self.radius)
            self.pose_time = time.monotonic()         # planning blocked the odometry
            if not path:
                self.finish(f'ABORTED: no safe path to point {self.index + 1}')
                return
            self.path, self.follower = path, Follower(path, self.speed)
            return
        cmd = self.follower.step(*self.pose)
        if cmd is None or math.dist(self.pose[:2], goal) < 0.15:
            self.index += 1
            self.follower, self.retries = None, 0
            if self.index >= len(self.waypoints):
                self.finish('route complete')
            return
        v, w = limit_turn(*cmd, self.min_radius)
        if self.follower.error > 0.3:
            self.replan('off the path, planning again')
            return
        # guard: would the next 0.3 m touch a wall or obstacle?
        d = 1 if v > 0 else -1
        if not clear_ahead(self.arena, self.pose, v, w):
            self.replan('too close, planning again')
            return
        self.text = (f'point {self.index + 1}/{len(self.waypoints)}  '
                     f'{math.dist(self.pose[:2], goal):.1f} m  {"forward" if d > 0 else "reverse"}')
        self.drive(v, w)

    def publish_map(self):
        self.map_pub.publish(String(data=json.dumps({
            'size': [self.arena.length, self.arena.width], 'obstacles': self.arena.obstacles,
            'waypoints': self.waypoints, 'pose': self.pose,
            'path': [[round(p[0], 2), round(p[1], 2)] for p in self.path]})))


def main():
    rclpy.init()
    node = Navigator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except KeyboardInterrupt:          # second Ctrl+C from ros2 launch
            pass
