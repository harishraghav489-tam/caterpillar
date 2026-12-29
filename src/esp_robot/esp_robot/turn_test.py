#!/usr/bin/env python3
"""Drive straight, then add a turn, and record commanded vs measured wheel RPM.

Run while the driver is running (close teleop, do not press keys or run a route):
    python3 turn_test.py                 # 4 s straight, then 8 s left turn
    python3 turn_test.py --w -0.25       # right turn
The robot moves about 2.5 m. Ctrl+C stops it.
"""
import argparse
import csv
import json
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from std_msgs.msg import String

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--v', type=float, default=0.2)
ap.add_argument('--w', type=float, default=0.25)
ap.add_argument('--straight', type=float, default=4.0)
ap.add_argument('--turn', type=float, default=8.0)
args = ap.parse_args()

rclpy.init()
node = rclpy.create_node('turn_test')
pub = node.create_publisher(Twist, 'cmd_vel', 10)
latest = {}
node.create_subscription(String, 'esp/status', lambda m: latest.update(json.loads(m.data)), 10)


def send(v, w):
    msg = Twist()
    msg.linear.x, msg.angular.z = float(v), float(w)
    pub.publish(msg)


end = time.time() + 5
while time.time() < end and not (latest.get('enc_live') and pub.get_subscription_count()):
    rclpy.spin_once(node, timeout_sec=0.1)
if not latest.get('enc_live') or latest.get('estop'):
    raise SystemExit('Not ready: start the driver, check encoders are live and E-stop is off')

rows, start, next_send = [], time.time(), 0.0
try:
    while (t := time.time() - start) < args.straight + args.turn and not latest.get('estop'):
        phase = 'straight' if t < args.straight else 'turn'
        if t >= next_send:
            send(args.v, 0.0 if phase == 'straight' else args.w)
            next_send = t + 0.1
            euler = (latest.get('imu') or {}).get('euler')
            rows.append([round(t, 2), phase, *latest['target'], *[round(r, 1) for r in latest['rpm']],
                         euler[0] if euler else ''])
        rclpy.spin_once(node, timeout_sec=0.02)
except KeyboardInterrupt:
    pass
finally:
    if rclpy.ok():
        send(0.0, 0.0)
        time.sleep(0.2)

name = time.strftime('turn_%H%M%S.csv')
with open(name, 'w', newline='') as f:
    out = csv.writer(f)
    out.writerow(['t', 'phase', 'tgt_FR', 'tgt_FL', 'tgt_BR', 'tgt_BL',
                  'rpm_FR', 'rpm_FL', 'rpm_BR', 'rpm_BL', 'euler_yaw'])
    out.writerows(rows)

turn = [r for r in rows if r[1] == 'turn']
if len(turn) > 30:
    print('\nTurn phase    target   first 1 s   last 2 s   settled after')
    for i, wheel in enumerate(('FR', 'FL', 'BR', 'BL')):
        target = turn[-1][2 + i]
        rpm = [r[6 + i] for r in turn]
        band = max(2.0, 0.15 * abs(target))
        bad = [k for k, v in enumerate(rpm) if abs(v - target) > band]
        settled = 'never' if bad and bad[-1] >= len(rpm) - 5 else \
            f'{turn[bad[-1] + 1][0] - args.straight if bad else 0:.1f} s'
        print(f'{wheel:10}{target:8}{sum(rpm[:10]) / 10:12.1f}{sum(rpm[-20:]) / 20:11.1f}{settled:>16}')

    def yaw_rate(part):
        ys = [(r[0], math.radians(r[10])) for r in part if r[10] != '']
        if len(ys) < 2:
            return float('nan')
        total = sum(math.atan2(math.sin(b[1] - a[1]), math.cos(b[1] - a[1])) for a, b in zip(ys, ys[1:]))
        return abs(total) / (ys[-1][0] - ys[0][0])

    print(f'Turn rate asked {abs(args.w):.2f} rad/s | first 2 s {yaw_rate(turn[:20]):.2f} '
          f'| last 2 s {yaw_rate(turn[-20:]):.2f}')
print(f'Saved {name}')
node.destroy_node()
rclpy.shutdown()