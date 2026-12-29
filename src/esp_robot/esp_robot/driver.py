"""Owns the serial port. cmd_vel -> closed-loop RPM, plus all telemetry topics."""
import json
import math
import time

import rclpy
import serial
from geometry_msgs.msg import TransformStamped, Twist, Vector3Stamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Imu, JointState, MagneticField
from std_msgs.msg import (Bool, Empty, Float32MultiArray, Int32, Int32MultiArray,
                          Int64MultiArray, String)
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from .motion import gravity_free, limit_turn
from .protocol import AXES, ERROR_RE, NAMES, Odom, classify, parse_imu, quat_yaw


class Driver(Node):
    def __init__(self):
        super().__init__('esp_driver')

        def p(name, default):
            return self.declare_parameter(name, default).value

        self.port = p('port', '/dev/ttyACM0')
        self.baud = p('baud', 115200)
        self.max_rpm = p('max_rpm', 100.0)
        self.cmd_timeout = p('cmd_vel_timeout', 0.5)
        self.imu_rate = p('imu_rate_ms', 100)
        self.gyro_deg = p('gyro_in_degrees', True)
        self.use_imu_yaw = p('use_imu_yaw', False)
        self.publish_tf = p('publish_tf', True)
        speed_period = p('speed_poll_period', 0.0)
        self.min_radius = p('min_turn_radius', 0.8)
        # BNO055 EULER heading counts clockwise, ROS counts anticlockwise
        self.heading_sign = p('heading_sign', -1.0)
        self.heading_live = False
        self.allow_spin = p('allow_spin', True)
        self.stall_time = p('stall_time', 2.0)          # s, 0 = off
        self.stall_since = self.slip_since = None
        self.blocked_until = 0.0
        self.slip = ''
        self.bias = [0.0, 0.0, 0.0]                     # gyro z, accel x, accel y
        self.still_since = None
        self.odom = Odom(p('wheel_radius', 0.11), p('track_width', 0.539),
                         p('encoder_cal', [-2325.0, 2352.0, 2362.0, 2352.0]), self.max_rpm)

        self.ser, self.buf, self.retry, self.setup_at = None, b'', 0.0, None
        self.estopped = False
        self.imu = {}
        self.enc_time = self.rx_time = 0.0
        self.cmd = (0.0, 0.0)            # last cmd_vel (v, w)
        self.cmd_time = None             # set while cmd_vel is in control
        self.target = [0, 0, 0, 0]       # RPM last asked for
        self.sent_target, self.sent_at = None, 0.0
        self.reported_speed = None
        self.imu_cal_line = ''
        self.last_error = ''

        def pub(kind, topic):
            return self.create_publisher(kind, topic, 20)

        self.odom_pub = pub(Odometry, 'odom')
        self.joint_pub = pub(JointState, 'joint_states')
        self.enc_pub = pub(Int64MultiArray, 'wheel/encoders')
        self.rpm_pub = pub(Float32MultiArray, 'wheel/rpm')
        self.imu_pub = pub(Imu, 'imu/data')
        self.mag_pub = pub(MagneticField, 'imu/mag')
        self.lin_pub = pub(Vector3Stamped, 'imu/linear_accel')
        self.euler_pub = pub(Vector3Stamped, 'imu/euler')
        self.rx_pub = pub(String, 'esp/rx')
        self.tx_pub = pub(String, 'esp/tx')
        self.err_pub = pub(String, 'esp/errors')
        self.estop_pub = pub(Bool, 'esp/estop')
        self.status_pub = pub(String, 'esp/status')
        self.tf = TransformBroadcaster(self)
        self.ekf_imu_pub = pub(Imu, 'imu/ekf')
        self.heading_pub = pub(Imu, 'imu/heading')
        self.halt_pub = pub(Empty, 'esp/halt')
        self.stall_pub = pub(Empty, 'esp/stall')

        def sub(kind, topic, fn):
            self.create_subscription(kind, topic, fn, 10)

        def join(head, data):
            self.command(head + ',' + ','.join(f'{v:g}' for v in data))

        sub(Twist, 'cmd_vel', self.on_cmd_vel)
        sub(Float32MultiArray, 'motor/rpm', lambda m: join('RPM', m.data))
        sub(Int32MultiArray, 'motor/pwm', lambda m: join('M', m.data))
        sub(Float32MultiArray, 'motor/rotate', lambda m: join('ROT', m.data))
        sub(Int32MultiArray, 'wheel/calibration', lambda m: join('CAL', m.data))
        sub(Int32, 'imu/rate_ms', lambda m: self.command(f'RATE,{m.data}'))
        sub(String, 'esp/command', lambda m: self.command(m.data))
        sub(Empty, 'conveyor', lambda _m: self.command('C'))
        sub(Empty, 'motor6', lambda _m: self.command('Z'))

        def service(name, fn):
            def cb(_req, res):
                res.success = bool(fn())
                res.message = f'{name}: {"sent" if res.success else "NOT sent"}'
                return res
            self.create_service(Trigger, name, cb)

        service('motor/stop', self.halt)
        service('motor/estop', self.estop)
        service('motor/reset_estop', self.reset_estop)
        service('imu/start', lambda: self.command('START'))
        service('imu/stop', lambda: self.command('STOP'))
        service('odom/reset', self.reset_odom)

        self.create_timer(0.01, self.read)
        self.create_timer(0.05, self.control)
        self.create_timer(0.1, lambda: self.send('ENC', quiet=True))
        self.create_timer(0.2, self.heartbeat)
        self.create_timer(0.1, self.publish_status)
        if speed_period > 0:
            self.create_timer(speed_period, lambda: self.send('SPEED', quiet=True))

    # ---------------- serial ----------------
    def error(self, text):
        self.last_error = text
        self.get_logger().error(text, throttle_duration_sec=1.0)
        self.err_pub.publish(String(data=text))

    def connect(self):
        if time.monotonic() < self.retry:
            return
        self.retry = time.monotonic() + 2.0
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0, write_timeout=0.2)
        except (serial.SerialException, OSError) as e:
            self.error(f'Cannot open {self.port}: {e}')
            return
        self.get_logger().info(f'Connected to {self.port}')
        self.buf, self.odom.last = b'', None
        self.send('S')
        self.setup_at = time.monotonic() + 2.0   # opening the port may reboot the ESP

    def drop(self, why):
        self.error(f'Serial link lost: {why}')
        try:
            self.ser.close()
        except Exception:
            pass
        self.ser, self.cmd_time, self.target = None, None, [0] * 4

    def send(self, cmd, quiet=False):
        if self.ser is None:
            if not quiet:
                self.error(f'Not connected, not sent: {cmd}')
            return False
        try:
            self.ser.write((cmd + '\n').encode())
        except (serial.SerialException, OSError) as e:
            self.drop(e)
            return False
        if not quiet:
            self.tx_pub.publish(String(data=cmd))
        return True

    def read(self):
        if self.ser is None:
            self.connect()
            return
        try:
            self.buf += self.ser.read(self.ser.in_waiting or 1)
        except (serial.SerialException, OSError) as e:
            self.drop(e)
            return
        *lines, self.buf = self.buf.split(b'\n')
        self.buf = self.buf[-2048:]
        for raw in lines:
            line = raw.decode(errors='replace').strip()
            if line:
                self.on_line(line)

    def on_line(self, line):
        now = self.rx_time = time.monotonic()
        self.rx_pub.publish(String(data=line))
        if ERROR_RE.search(line):
            self.error(line)
            return
        imu = parse_imu(line)
        if imu:
            for kind, vals in imu.items():
                self.imu[kind] = (vals, now)
            self.publish_imu(imu)
            return
        kind, vals = classify(line)
        if kind == 'enc':
            self.enc_time = now
            q = self.fresh('quat') if self.use_imu_yaw else None
            self.odom.update(vals, now, quat_yaw(q) if q else None)
            self.publish_wheels()
        elif kind == 'speed':
            self.reported_speed = vals
        elif kind == 'cal':
            if vals != [float(v) for v in self.odom.cal]:
                self.odom.cal, self.odom.last = vals, None
        elif 'cal' in line.lower():
            self.imu_cal_line = line

    def fresh(self, kind):
        vals, stamp = self.imu.get(kind, (None, 0.0))
        return vals if time.monotonic() - stamp < max(1.5, self.imu_rate / 400) else None

    def heartbeat(self):
        if not self.estopped:
            self.send('H', quiet=True)

    # ---------------- commands ----------------
    def command(self, text):
        """Checks and sends any typed or topic command."""
        parts = [s.strip() for s in text.strip().split(',')]
        head = parts[0].upper()
        if not head or '\n' in text:
            return False
        if head == 'E':
            return self.estop()
        if head == 'S':
            return self.halt()
        if head == 'R':
            return self.reset_estop()
        try:
            vals = [float(s) for s in parts[1:]]
            if not all(map(math.isfinite, vals)):
                vals = None
        except ValueError:
            vals = None
        if head in ('M', 'RPM', 'ROT'):
            if self.estopped:
                self.error('E-stop active, reset first')
                return False
            limit = 100 if head == 'M' else self.max_rpm
            need = 5 if head == 'ROT' else 4
            if vals is None or len(vals) != need or any(
                    abs(v) > limit for v in (vals[-1:] if head == 'ROT' else vals)):
                self.error(f'Bad {head} command: needs {need} numbers, limit {limit:g}')
                return False
            self.cmd_time = None                     # manual command takes over
            self.target = vals if head == 'RPM' else [0] * 4
        elif head in ('C', 'Z') and self.estopped:
            self.error('E-stop active, reset first')
            return False
        elif head == 'RATE':
            if vals is None or len(vals) != 1 or not 10 <= vals[0] <= 60000:
                self.error('RATE must be 10..60000 ms')
                return False
            self.imu_rate = int(vals[0])
        elif head == 'CAL' and len(parts) > 1:
            if vals is None or len(vals) != 4 or any(abs(v) < 100 for v in vals):
                self.error('CAL needs 4 values, each at least 100 in size')
                return False
            self.odom.cal, self.odom.last = vals, None
        return self.send(','.join([head] + parts[1:]))

    def stop(self, reason=''):
        self.cmd_time, self.target, self.sent_target = None, [0] * 4, None
        ok = self.send('S', quiet=True)
        if ok:
            self.tx_pub.publish(String(data=f'S   ({reason})' if reason else 'S'))
        return ok

    def halt(self):
        """Operator stop: also cancels a running route."""
        self.halt_pub.publish(Empty())
        return self.stop('operator')

    def estop(self):
        self.estopped, self.cmd_time, self.target = True, None, [0] * 4
        ok = self.send('E')
        self.estop_pub.publish(Bool(data=True))
        return ok

    def reset_estop(self):
        self.stop()
        if not self.send('R'):
            return False
        self.estopped = False
        self.estop_pub.publish(Bool(data=False))
        return True

    def reset_odom(self):
        self.odom.reset()
        return True

    # ---------------- cmd_vel ----------------
    def on_cmd_vel(self, msg):
        v, w = msg.linear.x, msg.angular.z
        if math.isfinite(v) and math.isfinite(w):
            self.cmd = (v, w)
            if not self.estopped and time.monotonic() > self.blocked_until and (v or w or self.cmd_time):
                self.cmd_time = time.monotonic()

    def control(self):
        """20 Hz: turn the latest cmd_vel into RPM; the ESP closes the speed loop."""
        now = time.monotonic()
        self.monitor(now)
        if self.heading_live and not self.fresh('euler'):
            self.heading_live = False
            self.error('EULER yaw stopped: EKF heading is frozen, route cancelled')
            self.halt_pub.publish(Empty())
        if self.setup_at and now > self.setup_at:
            self.setup_at = None
            for cmd in ('ENC_CAL', f'RATE,{self.imu_rate}', 'START'):
                self.send(cmd)
        if self.cmd_time is None:
            self.sent_target = None
            return
        if self.cmd == (0.0, 0.0):
            self.stop('zero cmd_vel received')
            return
        if now - self.cmd_time > self.cmd_timeout:
            self.stop(f'no cmd_vel for {now - self.cmd_time:.2f} s')
            return
        v, w = limit_turn(*self.cmd, self.min_radius)
        if not v and not self.allow_spin:
            self.stop('spinning in place is disabled')
            return
        to_rpm = 60.0 / (2.0 * math.pi * self.odom.radius)
        right = (v + w * self.odom.track / 2.0) * to_rpm
        left = (v - w * self.odom.track / 2.0) * to_rpm
        k = min(1.0, self.max_rpm / max(abs(right), abs(left), 1e-9))   # keeps the curve
        r, l = round(right * k), round(left * k)
        self.target = [r, l, r, l]                                      # FR FL BR BL
        # send on change, and repeat once a second in case a line was lost
        if self.target != self.sent_target or now - self.sent_at > 1.0:
            if self.send(f'RPM,{r},{l},{r},{l}', quiet=self.target == self.sent_target):
                self.sent_target, self.sent_at = self.target, now

    # ---------------- stall / slip ----------------
    def monitor(self, now):
        o = self.odom
        live = now - self.enc_time < 0.5
        # stall: a wheel is asked to turn but is not
        stalled = live and any(abs(t) >= 5 and r * (1 if t > 0 else -1) < 0.3 * abs(t)
                               for t, r in zip(self.target, o.rpm))
        self.stall_since = (self.stall_since or now) if stalled else None
        if self.stall_time and self.stall_since and now - self.stall_since > self.stall_time:
            self.stall_since, self.blocked_until = None, now + 1.0
            self.error('STALL: a wheel is not turning, motors stopped')
            self.stop('stall')
            self.stall_pub.publish(Empty())
        # slip: wheels and gyro disagree about turning (signs ignored: any mounting)
        g = self.fresh('gyro')
        slipping = False
        if g and live:
            gyro = abs(g[2] * (math.pi / 180 if self.gyro_deg else 1.0) - self.bias[0])
            wheel = abs(o.w)
            slipping = (wheel > 0.15 and gyro < 0.3 * wheel) or gyro > wheel + 0.25
        self.slip_since = (self.slip_since or now) if slipping else None
        if self.stall_since:
            self.slip = 'wheel stalling'
        elif self.slip_since and now - self.slip_since > 0.5:
            self.slip = 'turn slip'
        else:
            self.slip = ''

    def publish_heading(self, degrees):
        """The sensor's own yaw, for the EKF. Sent as base_link so only the sign
        depends on how the sensor is mounted."""
        self.heading_live = True
        yaw = self.heading_sign * math.radians(degrees)
        m = self.stamped(Imu(), 'base_link')
        m.orientation.z, m.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        for i in (0, 4, 8):
            m.orientation_covariance[i] = 0.005
        m.angular_velocity_covariance[0] = m.linear_acceleration_covariance[0] = -1.0
        self.heading_pub.publish(m)

    def publish_ekf_imu(self):
        """Gravity-free acceleration and bias-corrected gyro, for the EKF only."""
        g, a, q, lin = (self.fresh(k) for k in ('gyro', 'acc', 'quat', 'linear'))
        if not g:
            return
        gz = g[2] * (math.pi / 180 if self.gyro_deg else 1.0)
        if not lin and a and q:
            lin = gravity_free(a, q)
        now = time.monotonic()
        still = not any(self.target) and all(abs(r) < 0.5 for r in self.odom.rpm)
        self.still_since = (self.still_since or now) if still else None
        if self.still_since and now - self.still_since > 1.0:     # learn the offsets at rest
            sample = [gz, lin[0] if lin else 0.0, lin[1] if lin else 0.0]
            self.bias = [b + 0.05 * (max(-1.0, min(1.0, s)) - b) for b, s in zip(self.bias, sample)]
        m = self.stamped(Imu(), 'imu_link')
        m.orientation_covariance[0] = -1.0
        m.angular_velocity.z = gz - self.bias[0]
        for i in (0, 4, 8):
            m.angular_velocity_covariance[i] = 0.001
        if lin:
            m.linear_acceleration.x = lin[0] - self.bias[1]
            m.linear_acceleration.y = lin[1] - self.bias[2]
            for i in (0, 4, 8):
                m.linear_acceleration_covariance[i] = 0.5
        else:
            m.linear_acceleration_covariance[0] = -1.0
        self.ekf_imu_pub.publish(m)

    # ---------------- publishing ----------------
    def stamped(self, msg, frame):
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame
        return msg

    @staticmethod
    def set_xyz(target, v, k=1.0):
        target.x, target.y, target.z = (float(a) * k for a in v)

    def publish_imu(self, new):
        if 'gyro' in new:
            self.publish_ekf_imu()
        if 'euler' in new:
            self.publish_heading(new['euler'][0])
        q, g, a = self.fresh('quat'), self.fresh('gyro'), self.fresh('acc')
        if 'quat' in new or (not q and ('gyro' in new or 'acc' in new)):
            m = self.stamped(Imu(), 'imu_link')
            if q:
                o = m.orientation
                o.w, o.x, o.y, o.z = q
            else:
                m.orientation_covariance[0] = -1.0
            if g:
                self.set_xyz(m.angular_velocity, g, math.pi / 180 if self.gyro_deg else 1.0)
            else:
                m.angular_velocity_covariance[0] = -1.0
            if a:
                self.set_xyz(m.linear_acceleration, a)
            else:
                m.linear_acceleration_covariance[0] = -1.0
            for i in (0, 4, 8):
                if q:
                    m.orientation_covariance[i] = 0.05
                if g:
                    m.angular_velocity_covariance[i] = 0.001
                if a:
                    m.linear_acceleration_covariance[i] = 0.1
            self.imu_pub.publish(m)
        if 'mag' in new:
            m = self.stamped(MagneticField(), 'imu_link')
            self.set_xyz(m.magnetic_field, new['mag'], 1e-6)          # assumes microtesla
            self.mag_pub.publish(m)
        if 'linear' in new:
            m = self.stamped(Vector3Stamped(), 'imu_link')
            self.set_xyz(m.vector, new['linear'])
            self.lin_pub.publish(m)
        if 'euler' in new:
            yaw, roll, pitch = new['euler']
            m = self.stamped(Vector3Stamped(), 'imu_link')
            self.set_xyz(m.vector, (roll, pitch, yaw))
            self.euler_pub.publish(m)

    def publish_wheels(self):
        o = self.odom
        self.enc_pub.publish(Int64MultiArray(data=o.counts))
        self.rpm_pub.publish(Float32MultiArray(data=[float(r) for r in o.rpm]))
        qz, qw = math.sin(o.yaw / 2), math.cos(o.yaw / 2)
        m = self.stamped(Odometry(), 'odom')
        m.child_frame_id = 'base_link'
        m.pose.pose.position.x, m.pose.pose.position.y = o.x, o.y
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = qz, qw
        m.twist.twist.linear.x, m.twist.twist.angular.z = o.v, o.w
        for i, var in ((0, 0.05), (7, 0.05), (14, 1e6), (21, 1e6), (28, 1e6), (35, 0.2)):
            m.pose.covariance[i] = var
        # vx, vy (no sideways motion), ..., yaw rate (poor on skid steer)
        for i, var in ((0, 0.01), (7, 0.01), (14, 1e6), (21, 1e6), (28, 1e6), (35, 0.5)):
            m.twist.covariance[i] = var
        if self.slip:                                   # trust the wheels much less
            m.twist.covariance[0], m.twist.covariance[35] = 0.5, 5.0
        self.odom_pub.publish(m)
        if self.publish_tf:
            t = self.stamped(TransformStamped(), 'odom')
            t.child_frame_id = 'base_link'
            t.transform.translation.x, t.transform.translation.y = o.x, o.y
            t.transform.rotation.z, t.transform.rotation.w = qz, qw
            self.tf.sendTransform(t)
        j = self.stamped(JointState(), '')
        j.name = [n + '_wheel_joint' for n in NAMES]
        j.position = [o.revs(i) * 2 * math.pi for i in range(4)]
        j.velocity = [r * 2 * math.pi / 60 for r in o.rpm]
        self.joint_pub.publish(j)

    def publish_status(self):
        """Everything the dashboard shows, in one JSON message."""
        now, o = time.monotonic(), self.odom
        live = now - self.enc_time < 1.0
        if not live:
            o.rpm, o.v, o.w = [0.0] * 4, 0.0, 0.0
        self.status_pub.publish(String(data=json.dumps({
            'connected': self.ser is not None, 'port': self.port, 'estop': self.estopped,
            'rx_age': now - self.rx_time if self.rx_time else None, 'enc_live': live,
            'counts': o.counts, 'revs': [o.revs(i) for i in range(4)], 'rpm': o.rpm,
            'target': self.target, 'reported': self.reported_speed, 'cal': o.cal,
            'x': o.x, 'y': o.y, 'yaw': o.yaw, 'v': o.v, 'w': o.w,
            'cmd_v': self.cmd[0] if self.cmd_time else 0.0,
            'cmd_w': self.cmd[1] if self.cmd_time else 0.0,
            'source': 'cmd_vel' if self.cmd_time else 'manual / idle',
            'imu': {k: self.fresh(k) for k in AXES}, 'imu_cal': self.imu_cal_line,
            'imu_rate': self.imu_rate, 'slip': self.slip, 'error': self.last_error})))

    def shutdown(self):
        if self.ser:
            self.send('S', quiet=True)
            self.send('STOP', quiet=True)
            try:
                self.ser.flush()
                self.ser.close()
            except Exception:
                pass


def main():
    # keep ROS alive during Ctrl+C / launch shutdown so 'S' still gets sent
    import signal
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    node = Driver()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # a second Ctrl+C must not interrupt
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
