"""ESP reply parsing and odometry (no ROS here).

ENC is confirmed from the robot. Other formats are assumptions: adjust parse_imu() / classify() if yours differ.
"""
import math
import re

NAMES = ('front_right', 'front_left', 'back_right', 'back_left')
RIGHT, LEFT = (0, 2), (1, 3)
ERROR_RE = re.compile(r'fail|error|fault', re.I)
NUM = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'

# ------------------------------------------------------------------ parsing
# Best-effort: the exact reply formats of the firmware are assumptions.
IMU_KEYS = {'quat': 'quat', 'quaternion': 'quat', 'euler': 'euler', 'gyro': 'gyro',
            'acc': 'acc', 'accel': 'acc', 'accelerometer': 'acc', 'mag': 'mag',
            'magnetometer': 'mag', 'linear': 'linear', 'lin': 'linear'}
KEY_RE = re.compile(r'(?<![A-Za-z])(%s)(?![A-Za-z])' % '|'.join(sorted(IMU_KEYS, key=len, reverse=True)), re.I)
AXES = {'quat': ('w', 'x', 'y', 'z'), 'euler': ('yaw', 'roll', 'pitch'),
        'gyro': ('x', 'y', 'z'), 'acc': ('x', 'y', 'z'), 'mag': ('x', 'y', 'z'),
        'linear': ('x', 'y', 'z')}
LABEL_RE = re.compile(r'(?<![A-Za-z])(yaw|roll|pitch|q?[wxyz])\s*["\']?\s*[:=]?\s*(%s)' % NUM, re.I)


def parse_imu(line):
    """{'gyro': [x,y,z], 'quat': [w,x,y,z], ...} for every complete group in the line."""
    hits = list(KEY_RE.finditer(line))
    out = {}
    for i, hit in enumerate(hits):
        kind = IMU_KEYS[hit[1].lower()]
        seg = line[hit.end():hits[i + 1].start() if i + 1 < len(hits) else len(line)]
        seg = re.sub(r'\([^)]*\)|m/s\^?2', ' ', seg)        # drop units
        named = {k.lower().lstrip('q') if kind == 'quat' else k.lower(): float(v)
                 for k, v in LABEL_RE.findall(seg)}
        if all(a in named for a in AXES[kind]):
            out[kind] = [named[a] for a in AXES[kind]]
        else:
            vals = [float(v) for v in re.findall(NUM, seg)]
            if len(vals) == len(AXES[kind]):
                out[kind] = vals
    return out


def four_numbers(line):
    """Four values from e.g. 'ENC,1,2,3,4', 'M1:1 M2:2 ...' or '1 2 3 4'."""
    s = re.sub(r'(?<![A-Za-z])(?:motor|m|e)\s*[1-4]\s*[:=]', ' ', line, flags=re.I)
    s = re.sub(r'[A-Za-z_()/]+\s*[:=]?', ' ', s)
    vals = re.findall(NUM, s)
    # this firmware sends 'ENC,a,b,c,d,0,0': only the first four are wheels
    if len(vals) == 6 and re.match(r'\s*(enc|speed|rpm)', line, re.I):
        vals = vals[:4]
    return [float(v) for v in vals] if len(vals) == 4 else None


def classify(line):
    """Returns (kind, values) for wheel data, else (None, None)."""
    low = line.lower()
    if low.startswith('ack'):
        return None, None
    vals = four_numbers(line)
    if vals is None:
        return None, None
    if 'cal' in low:
        # IMU calibration status is 0..3, wheel calibration is in the thousands
        return ('cal', vals) if all(abs(v) >= 100 for v in vals) else (None, None)
    if 'speed' in low or 'rpm' in low:
        return 'speed', vals
    bare = re.fullmatch(r'[-\d\s,;]+', line)
    if (re.match(r'\s*enc', low) or re.match(r'\s*(motor|m|e)\s*1\s*[:=]', low) or bare) \
            and all(v.is_integer() for v in vals):
        return 'enc', [int(v) for v in vals]
    return None, None


def quat_yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


# ------------------------------------------------------------------ odometry
class Odom:
    def __init__(self, radius, track, cal, max_rpm):
        self.radius, self.track, self.cal, self.max_rpm = radius, track, list(cal), max_rpm
        self.counts, self.zero, self.rpm = [0] * 4, [0] * 4, [0.0] * 4
        self.last = None
        self.reset()

    def reset(self):
        self.x = self.y = self.yaw = self.v = self.w = 0.0
        self.path = [(0.0, 0.0)]

    def revs(self, i):
        # signed counts/rev: a negative value means the count falls when driving forward
        return (self.counts[i] - self.zero[i]) / self.cal[i]

    def update(self, counts, now, imu_yaw=None):
        last = self.last
        if last is None:
            self.zero = list(counts)
        self.counts, self.last = list(counts), (list(counts), now, imu_yaw)
        if last is None:
            return
        prev, stamp, prev_yaw = last
        dt = max(now - stamp, 1e-3)
        turns = [(c - p) / k for c, p, k in zip(counts, prev, self.cal)]
        limit = 3 * self.max_rpm / 60 * max(dt, 0.1)
        if any(abs(t) > limit for t in turns):   # ESP reset or bad line: re-baseline
            return
        self.rpm = [t / dt * 60 for t in turns]
        dist = [t * 2 * math.pi * self.radius for t in turns]
        right = sum(dist[i] for i in RIGHT) / 2
        left = sum(dist[i] for i in LEFT) / 2
        d = (right + left) / 2
        if imu_yaw is not None and prev_yaw is not None:
            dth = wrap(imu_yaw - prev_yaw)
        else:
            dth = (right - left) / self.track
        self.x += d * math.cos(self.yaw + dth / 2)
        self.y += d * math.sin(self.yaw + dth / 2)
        self.yaw = wrap(self.yaw + dth)
        self.v, self.w = d / dt, dth / dt
        px, py = self.path[-1]
        if math.hypot(self.x - px, self.y - py) > 0.01:
            self.path = (self.path + [(self.x, self.y)])[-2000:]
