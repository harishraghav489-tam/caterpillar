"""One-screen dashboard with a serial command line. Uses ROS topics only."""
import json
import math
import queue
import re
import threading
import time
import tkinter as tk
from tkinter import ttk

import rclpy
from geometry_msgs.msg import Point, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Empty, String
from std_srvs.srv import Trigger

from .protocol import AXES, NAMES, classify, parse_imu

# streamed lines hidden from the log unless the checkbox is ticked
NOISE_RE = re.compile(r'^(-+$|TIME:|ACK,H,OK|CAL,SYS:)')
KEYS = {'w': (1, 0), 's': (-1, 0), 'a': (0, 1), 'd': (0, -1)}


class Dashboard:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node('esp_dashboard')
        self.pub = self.node.create_publisher(String, 'esp/command', 10)
        self.srv = {n: self.node.create_client(Trigger, n) for n in
                    ('motor/stop', 'motor/estop', 'motor/reset_estop', 'odom/reset',
                     'nav/start', 'nav/preview', 'nav/cancel')}
        self.data, self.data_time = None, 0.0
        self.history, self.hpos = [], 0
        self.cmd_pub = self.node.create_publisher(Twist, 'cmd_vel', 10)
        self.held, self.release_jobs, self.driving = set(), {}, False
        self.repeating = set()
        self.path, self.lines, self.rate = [], 0, 0
        self.events = queue.Queue()
        self.nav = 'not running'
        self.ekf, self.ekf_time, self.ekf_path = None, 0.0, []
        self.pose_pub = self.node.create_publisher(PoseWithCovarianceStamped, 'set_pose', 10)
        self.map, self.map_scale = None, 1.0
        self.add_pub = self.node.create_publisher(Point, 'nav/add_obstacle', 10)
        self.clear_pub = self.node.create_publisher(Empty, 'nav/clear_obstacles', 10)
        self.build()

        def sub(kind, topic, fn, depth):       # callbacks run later, on the Tk thread
            self.node.create_subscription(kind, topic, lambda m: self.events.put((fn, m)), depth)

        sub(String, 'esp/status', self.on_status, 10)
        sub(String, 'nav/state', lambda m: setattr(self, 'nav', m.data), 10)
        sub(Odometry, 'odometry/filtered', self.on_ekf, 10)
        sub(String, 'nav/map', lambda m: setattr(self, 'map', json.loads(m.data)), 2)
        sub(String, 'esp/rx', lambda m: self.on_rx(m.data), 200)
        sub(String, 'esp/tx', lambda m: self.log('> ' + m.data, 'tx'), 50)
        sub(String, 'esp/errors', lambda m: self.log('!! ' + m.data, 'err'), 50)
        threading.Thread(target=self.spin_ros, daemon=True).start()
        self.drain()
        self.tick()
        self.count_rate()
        self.drive_tick()

    # ---------------- layout ----------------
    def build(self):
        self.root = root = tk.Tk()
        root.title('ESP32-S3 Robot Dashboard')
        root.geometry('1150x820')
        mono = 'TkFixedFont'

        top = tk.Frame(root)
        top.pack(fill='x', padx=4, pady=4)
        for text, name, color, fg in (('STOP MOTORS', 'motor/stop', 'orange', 'black'),
                                      ('E-STOP (Esc)', 'motor/estop', 'red', 'white'),
                                      ('Reset E-stop', 'motor/reset_estop', None, 'black'),
                                      ('Reset odom', 'odom/reset', None, 'black'),
                                      ('Preview', 'nav/preview', None, 'black'),
                                      ('Start route', 'nav/start', 'palegreen', 'black'),
                                      ('Cancel route', 'nav/cancel', None, 'black')):
            b = tk.Button(top, text=text, fg=fg, height=2, command=lambda n=name: self.button(n))
            if color:
                b.config(bg=color, activebackground=color)
            b.pack(side='left', padx=2)
        self.state = tk.Label(top, text='Waiting for driver...', fg='red', justify='left')
        self.state.pack(side='left', padx=10)

        body = tk.Frame(root)
        body.pack(fill='x', padx=4)

        wheels = tk.LabelFrame(body, text='Wheels / encoders')
        wheels.grid(row=0, column=0, sticky='nsew', padx=2)
        heads = ('Motor', 'Counts', 'Revs', 'RPM', 'Target', 'Counts/rev')
        for c, h in enumerate(heads):
            tk.Label(wheels, text=h, width=12 if c == 0 else 8).grid(row=0, column=c)
        self.cells = []
        for r, name in enumerate(NAMES, 1):
            tk.Label(wheels, text=f'{r} {name}', anchor='w').grid(row=r, column=0, sticky='w')
            row = [tk.Label(wheels, text='-', font=mono, width=8, anchor='e') for _ in heads[1:]]
            for c, lab in enumerate(row, 1):
                lab.grid(row=r, column=c)
            self.cells.append(row)
        self.motion = tk.Label(wheels, font=mono, justify='left', anchor='w')
        self.motion.grid(row=5, column=0, columnspan=6, sticky='w', pady=6)

        imu = tk.LabelFrame(body, text='IMU')
        imu.grid(row=0, column=1, sticky='nsew', padx=2)
        self.imu_label = tk.Label(imu, font=mono, justify='left', anchor='nw', width=44, height=9)
        self.imu_label.pack(anchor='w')

        odo = tk.LabelFrame(body, text='Odometry')
        odo.grid(row=0, column=2, sticky='nsew', padx=2)
        self.pose = tk.Label(odo, font=mono, justify='left')
        self.pose.pack()
        self.canvas = tk.Canvas(odo, width=380, height=220, bg='white')
        self.canvas.pack()
        tk.Label(odo, text='Arena: left-click adds a 0.25 m obstacle, right-click clears added').pack()
        self.canvas.bind('<Button-1>', self.add_obstacle)
        self.canvas.bind('<Button-3>', lambda _e: self.clear_pub.publish(Empty()))

        middle = tk.Frame(root)
        middle.pack(fill='x', padx=6, pady=4)
        quick = tk.LabelFrame(middle, text='Quick commands')
        quick.pack(side='left', fill='y')
        cmds = ('IMU', 'ACC', 'GYRO', 'MAG', 'EULER', 'QUAT', 'LINEAR', 'CAL', 'START', 'STOP',
                'RATE,100', 'RATE,1000', 'ENC', 'ENC_CAL', 'SPEED', 'HELP', 'C', 'Z')
        for i, cmd in enumerate(cmds):
            label = {'C': 'Conveyor (C)', 'Z': 'Motor 6 (Z)', 'STOP': 'STOP IMU'}.get(cmd, cmd)
            ttk.Button(quick, text=label, width=11,
                       command=lambda x=cmd: self.send(x)).grid(row=i // 6, column=i % 6)

        drive = tk.LabelFrame(middle, text='Drive /cmd_vel: hold W A S D (Space = stop)')
        drive.pack(side='left', fill='both', expand=True, padx=(6, 0))
        self.key_buttons = {}
        for key, text, r, c in (('w', 'W ▲', 0, 1), ('a', '◀ A', 1, 0), ('s', 'S ▼', 1, 1), ('d', 'D ▶', 1, 2)):
            b = tk.Button(drive, text=text, width=5, height=2)
            b.grid(row=r, column=c, padx=1, pady=1)
            b.bind('<ButtonPress-1>', lambda _e, k=key: self.press(k))
            b.bind('<ButtonRelease-1>', lambda _e, k=key: self.release(k))
            self.key_buttons[key] = b
        self.speed = tk.Scale(drive, label='speed m/s', from_=0.05, to=1.0, resolution=0.05, orient='horizontal')
        self.speed.set(0.2)
        self.speed.grid(row=0, column=3, padx=6)
        self.turn = tk.Scale(drive, label='turn rad/s', from_=0.1, to=2.0, resolution=0.1, orient='horizontal')
        self.turn.set(0.8)
        self.turn.grid(row=1, column=3, padx=6)

        serial_box = tk.LabelFrame(root, text='Serial log and command line')
        serial_box.pack(fill='both', expand=True, padx=6, pady=4)
        opts = tk.Frame(serial_box)
        opts.pack(fill='x')
        self.show_data = tk.BooleanVar(value=False)
        self.paused = tk.BooleanVar(value=False)
        tk.Checkbutton(opts, text='Show streaming lines (ENC, IMU, TIME, ACK,H)', variable=self.show_data).pack(side='left')
        tk.Checkbutton(opts, text='Pause', variable=self.paused).pack(side='left')
        ttk.Button(opts, text='Clear', command=lambda: self.text.delete('1.0', 'end')).pack(side='left')
        ttk.Button(opts, text='Save log', command=self.save).pack(side='left')

        line = tk.Frame(serial_box)
        line.pack(side='bottom', fill='x')
        tk.Label(line, text='Command >').pack(side='left')
        self.entry = tk.Entry(line, font=mono)
        self.entry.pack(side='left', fill='x', expand=True)
        ttk.Button(line, text='Send', command=self.enter).pack(side='left')
        self.entry.bind('<Return>', lambda _e: self.enter())
        self.entry.bind('<Up>', lambda _e: self.recall(-1))
        self.entry.bind('<Down>', lambda _e: self.recall(1))

        self.text = tk.Text(serial_box, height=8, font=mono)
        self.text.pack(fill='both', expand=True)
        self.text.tag_config('tx', foreground='blue')
        self.text.tag_config('err', foreground='red')
        root.bind('<Escape>', lambda _e: self.button('motor/estop'))
        root.bind('<space>', lambda e: None if self.typing(e.widget) else self.button('motor/stop'))
        for key in KEYS:
            for k in (key, key.upper()):
                root.bind(f'<KeyPress-{k}>', lambda e, k=key: None if self.typing(e.widget) else self.key_down(k))
                root.bind(f'<KeyRelease-{k}>', lambda e, k=key: self.key_up(k))
        # clicking anywhere outside a text box gives the keyboard back to driving
        root.bind_all('<Button-1>', lambda e: None if self.typing(e.widget) else root.focus_set(), add='+')
        root.bind('<FocusOut>', lambda e: self.release_all() if e.widget is root and not root.focus_displayof() else None)
        root.focus_set()

    # ---------------- driving ----------------
    @staticmethod
    def typing(widget):
        return isinstance(widget, (tk.Entry, tk.Text))

    def press(self, key):
        if key not in self.held and self.nav.startswith(('point', 'stuck', 'planning', 'off', 'too')):
            self.call('nav/cancel')                  # manual driving takes over
        job = self.release_jobs.pop(key, None)       # keyboard auto-repeat
        if job:
            self.root.after_cancel(job)
        self.held.add(key)
        self.key_buttons[key].config(relief='sunken')

    def key_down(self, key):
        if key in self.held:
            self.repeating.add(key)
        self.press(key)

    def key_up(self, key):
        # Auto-repeat (and VNC / remote desktop) sends release events while the key
        # is still down. Wait past the repeat delay until repeats have started.
        if key in self.held and key not in self.release_jobs:
            wait = 150 if key in self.repeating else 600
            self.release_jobs[key] = self.root.after(wait, lambda: self.release(key))

    def release(self, key):
        self.release_jobs.pop(key, None)
        self.held.discard(key)
        self.repeating.discard(key)
        self.key_buttons[key].config(relief='raised')

    def release_all(self):
        for job in self.release_jobs.values():
            self.root.after_cancel(job)
        self.release_jobs.clear()
        for key in list(self.held):
            self.release(key)

    def drive_tick(self):
        """10 Hz: publish cmd_vel while keys are held, then one zero on release."""
        self.root.after(100, self.drive_tick)
        msg = Twist()
        msg.linear.x = float(sum(KEYS[k][0] for k in self.held) * self.speed.get())
        msg.angular.z = float(sum(KEYS[k][1] for k in self.held) * self.turn.get())
        if self.held or self.driving:
            self.cmd_pub.publish(msg)
        self.driving = bool(self.held)

    def button(self, name):
        if name in ('motor/stop', 'motor/estop'):
            self.release_all()
            self.driving = False
            if self.srv['nav/cancel'].service_is_ready():
                self.call('nav/cancel')
        self.call(name)

    # ---------------- commands ----------------
    def send(self, cmd):
        if self.pub.get_subscription_count() == 0:
            self.log(f'!! driver not running, not sent: {cmd}', 'err')
            return
        self.pub.publish(String(data=cmd))

    def enter(self):
        cmd = self.entry.get().strip()
        if cmd:
            self.send(cmd)
            self.history.append(cmd)
            self.hpos = len(self.history)
            self.entry.delete(0, 'end')

    def recall(self, step):
        if self.history:
            self.hpos = max(0, min(len(self.history), self.hpos + step))
            self.entry.delete(0, 'end')
            if self.hpos < len(self.history):
                self.entry.insert(0, self.history[self.hpos])

    def call(self, name):
        if not self.srv[name].service_is_ready():
            self.log(f'!! driver not running, {name} NOT sent', 'err')
            return
        future = self.srv[name].call_async(Trigger.Request())
        future.add_done_callback(lambda f: self.events.put((self.log, f.result().message)))
        if name == 'odom/reset':
            self.path, self.ekf_path = [], []
            pose = PoseWithCovarianceStamped()        # also reset the EKF
            pose.header.frame_id = 'odom'
            pose.header.stamp = self.node.get_clock().now().to_msg()
            self.pose_pub.publish(pose)

    # ---------------- incoming ----------------
    def log(self, line, tag=''):
        if self.paused.get() and tag != 'err':
            return
        stamp = time.strftime('%H:%M:%S')
        self.text.insert('end', f'{stamp}  {line}\n', tag)
        if int(self.text.index('end-1c').split('.')[0]) > 2000:
            self.text.delete('1.0', '500.0')
        self.text.see('end')

    def on_rx(self, line):
        self.lines += 1
        is_data = bool(NOISE_RE.match(line)) or bool(parse_imu(line)) or classify(line)[0] == 'enc'
        if self.show_data.get() or not is_data:
            self.log(line)

    def save(self):
        name = time.strftime('esp_log_%Y%m%d_%H%M%S.txt')
        with open(name, 'w') as f:
            f.write(self.text.get('1.0', 'end'))
        self.log(f'saved {name} in the current folder')

    def on_status(self, msg):
        self.data, self.data_time = json.loads(msg.data), time.monotonic()

    # ---------------- refresh ----------------
    def spin_ros(self):
        try:
            rclpy.spin(self.node)
        except Exception:
            if rclpy.ok():
                raise

    def drain(self):
        self.root.after(30, self.drain)
        for _ in range(100):
            if self.events.empty():
                break
            fn, arg = self.events.get()
            fn(arg)

    def on_ekf(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.ekf, self.ekf_time = (p.x, p.y, yaw), time.monotonic()
        if not self.ekf_path or math.dist(self.ekf_path[-1], (p.x, p.y)) > 0.01:
            self.ekf_path = (self.ekf_path + [(p.x, p.y)])[-2000:]

    def count_rate(self):
        self.rate, self.lines = self.lines, 0
        self.root.after(1000, self.count_rate)

    def tick(self):
        self.root.after(100, self.tick)
        d = self.data
        if not d or time.monotonic() - self.data_time > 1.0:
            self.state.config(text='NO DRIVER DATA (values below are old)', fg='red')
            return
        age = '-' if d['rx_age'] is None else f"{d['rx_age']:.1f} s ago"
        imu_live = any(d['imu'].values())
        self.state.config(
            text=f"Serial: {'connected ' + d['port'] if d['connected'] else 'DISCONNECTED'}   "
                 f"last data: {age}   {self.rate} lines/s\n"
                 f"Encoders: {'live' if d['enc_live'] else 'NO DATA'}   "
                 f"IMU: {'live' if imu_live else 'no data'}   "
                 f"E-STOP: {'ACTIVE' if d['estop'] else 'off'}\nLast error: {d['error'][:70] or '-'}",
            fg='darkgreen' if d['connected'] and d['enc_live'] and not d['estop'] else 'red')
        for i, row in enumerate(self.cells):
            values = (d['counts'][i], f"{d['revs'][i]:.3f}", f"{d['rpm'][i]:.1f}",
                      f"{d['target'][i]:g}", f"{d['cal'][i]:g}")
            for lab, val in zip(row, values):
                lab.config(text=val)
        rep = '  '.join(f'{v:g}' for v in d['reported']) if d['reported'] else '- (press SPEED)'
        self.motion.config(text=f"Control : {d['source']}\n"
                                f"cmd_vel : v={d['cmd_v']:6.3f} m/s  w={d['cmd_w']:6.3f} rad/s\n"
                                f"Actual  : v={d['v']:6.3f} m/s  w={d['w']:6.3f} rad/s\n"
                                f"SPEED   : {rep}\n"
                                f"Slip    : {d['slip'] or '-'}\n"
                                f"Route   : {self.nav}")
        out = []
        for kind, names in AXES.items():
            v = d['imu'][kind]
            out.append(f'{kind.upper():6} ' + (' '.join(f'{n}={x:.2f}' for n, x in zip(names, v)) if v else '-'))
        out.append(f"RATE   {d['imu_rate']} ms")
        out.append(f"CAL    {d['imu_cal'][:36] or '- (press CAL)'}")
        self.imu_label.config(text='\n'.join(out))
        text = f"wheel x={d['x']:.2f} y={d['y']:.2f} yaw={math.degrees(d['yaw']):.0f}°"
        if self.ekf and time.monotonic() - self.ekf_time < 1.0:
            x, y, yaw = self.ekf
            text += f"\nEKF   x={x:.2f} y={y:.2f} yaw={math.degrees(yaw):.0f}°"
        else:
            text += '\nEKF   not running'
        self.pose.config(text=text)
        if self.map:
            self.draw_arena()
        else:
            self.draw(d['x'], d['y'], d['yaw'])

    def add_obstacle(self, e):
        if self.map:
            k = self.map_scale
            self.add_pub.publish(Point(x=(e.x - 10) / k, y=(210 - e.y) / k, z=0.25))

    def draw_arena(self):
        c, m = self.canvas, self.map
        c.delete('all')
        length, width = m['size']
        k = self.map_scale = min(360 / length, 200 / width)
        pt = lambda x, y: (10 + x * k, 210 - y * k)
        c.create_rectangle(*pt(0, width), *pt(length, 0), width=2)
        for ox, oy, r in m['obstacles']:
            c.create_oval(*pt(ox - r, oy + r), *pt(ox + r, oy - r), fill='saddlebrown')
        if len(m['path']) > 1:
            c.create_line(*[v for p in m['path'] for v in pt(*p)], fill='orange', width=2)
        for i, (wx, wy) in enumerate(m['waypoints'], 1):
            c.create_text(*pt(wx, wy), text=str(i), fill='red', font=('TkDefaultFont', 11, 'bold'))
        if m['pose']:
            x, y, a = m['pose']
            cs, sn = math.cos(a), math.sin(a)
            corners = ((0.455, 0.295), (-0.455, 0.295), (-0.455, -0.295), (0.455, -0.295))
            c.create_polygon(*[v for u, w in corners for v in pt(x + u * cs - w * sn, y + u * sn + w * cs)],
                             fill='', outline='blue', width=2)
            c.create_line(*pt(x, y), *pt(x + 0.55 * cs, y + 0.55 * sn), fill='blue', width=2, arrow='last')

    def draw(self, x, y, yaw):
        c = self.canvas
        c.delete('all')
        if not self.path or math.dist(self.path[-1], (x, y)) > 0.01:
            self.path = (self.path + [(x, y)])[-2000:]
        extent = max([1.0] + [max(abs(a), abs(b)) * 1.15 for a, b in self.path + self.ekf_path])
        k = 100 / extent
        pt = lambda a, b: (115 - b * k, 100 - a * k)      # x forward = up, y = left
        c.create_line(115, 0, 115, 200, fill='#ddd')
        c.create_line(0, 100, 230, 100, fill='#ddd')
        c.create_text(4, 196, anchor='sw', text=f'±{extent:.1f} m')
        if len(self.path) > 1:
            c.create_line(*[v for p in self.path for v in pt(*p)], fill='blue', width=2)
        if len(self.ekf_path) > 1:
            c.create_line(*[v for p in self.ekf_path for v in pt(*p)], fill='green', width=2)
        c.create_text(226, 196, anchor='se', text='blue=wheel  green=EKF')
        cx, cy = pt(x, y)
        cs, sn = math.cos(yaw), math.sin(yaw)
        c.create_line(cx, cy, cx - sn * 18, cy - cs * 18, fill='red', width=3, arrow='last')


def main():
    app = Dashboard()
    try:
        app.root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        app.node.destroy_node()
        rclpy.try_shutdown()
