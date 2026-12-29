"""Hybrid A*: forward/reverse arcs for a rectangular robot in a walled arena.

Arena frame: origin at one corner, x along the long side, y along the short side.
Obstacles and craters are circles (x, y, radius); the whole robot stays out.
"""
import heapq
import math

LENGTH, WIDTH = 0.91, 0.59          # wheelbase + wheel, track + tyre (m)
CELL, BINS, STEP = 0.1, 24, 0.25


def parse_points(text, size):
    """'1,2; 3,4' -> [(1,2), (3,4)]"""
    out = []
    for part in text.split(';'):
        if part.strip():
            vals = tuple(float(v) for v in part.split(','))
            if len(vals) != size or not all(map(math.isfinite, vals)):
                raise ValueError(f'expected {size} numbers in "{part}"')
            out.append(vals)
    return out


class Arena:
    def __init__(self, length=9.0, width=5.0, obstacles=(), margin=0.1):
        self.length, self.width, self.margin = length, width, margin
        self.obstacles = list(obstacles)

    def free(self, x, y, yaw, margin=None):
        m = self.margin if margin is None else margin
        c, s = math.cos(yaw), math.sin(yaw)
        hl, hw = LENGTH / 2, WIDTH / 2
        ex, ey = abs(c) * hl + abs(s) * hw, abs(s) * hl + abs(c) * hw
        if x - ex < m or x + ex > self.length - m or y - ey < m or y + ey > self.width - m:
            return False
        for ox, oy, r in self.obstacles:
            dx, dy = ox - x, oy - y
            fx, fy = dx * c + dy * s, -dx * s + dy * c
            if math.hypot(max(abs(fx) - hl, 0.0), max(abs(fy) - hw, 0.0)) < r + m:
                return False
        return True


def move(x, y, yaw, direction, curvature, dist):
    """Exact arc. curvature = yaw rate / forward speed magnitude."""
    new = yaw + curvature * dist
    if abs(curvature) > 1e-6:         # tiny values would round to no movement
        # travel heading is yaw (forward) or yaw + pi (reverse)
        x += direction * (math.sin(new) - math.sin(yaw)) / curvature
        y -= direction * (math.cos(new) - math.cos(yaw)) / curvature
    else:
        x += direction * dist * math.cos(yaw)
        y += direction * dist * math.sin(yaw)
    return x, y, math.atan2(math.sin(new), math.cos(new))


def distance_field(arena, goal):
    """Obstacle-aware distance to the goal on a grid (guides the search)."""
    nx, ny = int(arena.length / CELL) + 1, int(arena.width / CELL) + 1
    pad = WIDTH / 2

    def blocked(i, j):
        px, py = i * CELL, j * CELL
        return any(math.hypot(px - ox, py - oy) < r + pad for ox, oy, r in arena.obstacles)

    start = (round(goal[0] / CELL), round(goal[1] / CELL))
    dist, queue = {start: 0.0}, [(0.0, start)]
    steps = [(a, b, math.hypot(a, b) * CELL) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    while queue:
        d, (i, j) = heapq.heappop(queue)
        if d > dist[i, j]:
            continue
        for a, b, c in steps:
            n = (i + a, j + b)
            if 0 <= n[0] < nx and 0 <= n[1] < ny and d + c < dist.get(n, 1e9) and not blocked(*n):
                dist[n] = d + c
                heapq.heappush(queue, (d + c, n))
    return dist


def plan(arena, start, goal, radius=1.3, tolerance=0.2, limit=60000):
    """Returns [(x, y, yaw, direction), ...] from start to goal, or None."""
    margin = arena.margin if arena.free(*start) else 0.0     # allow leaving a tight spot
    field = distance_field(arena, goal)

    def h(x, y):
        return field.get((round(x / CELL), round(y / CELL)))

    def key(x, y, yaw, d):
        return (round(x / CELL), round(y / CELL), round(yaw / (2 * math.pi / BINS)) % BINS, d)

    nodes = [(*start, 0, -1)]                 # x, y, yaw, direction, parent
    best = {key(*start, 0): 0.0}
    queue = [(0.0, 0.0, 0)]
    count = 0
    while queue and count < limit:
        _, cost, idx = heapq.heappop(queue)
        x, y, yaw, direction, _parent = nodes[idx]
        if cost > best[key(x, y, yaw, direction)]:
            continue
        count += 1
        if math.hypot(x - goal[0], y - goal[1]) < tolerance:
            path = []
            while idx >= 0:
                px, py, pa, pd, idx = nodes[idx]
                path.append((px, py, pa, pd))
            path.reverse()
            if len(path) > 1:
                path[0] = (*path[0][:3], path[1][3])
            return path
        for d in (1, -1):
            for k in (0.0, 1 / radius, -1 / radius):
                mid = move(x, y, yaw, d, k, STEP / 2)
                end = move(x, y, yaw, d, k, STEP)
                if not (arena.free(*mid, margin) and arena.free(*end, margin)):
                    continue
                c = cost + STEP * (1.0 if d > 0 else 1.5) + (0.05 if k else 0.0)
                if direction and d != direction:
                    c += 1.0                  # changing gear
                kk = key(*end, d)
                hd = h(end[0], end[1])
                if hd is None or c >= best.get(kk, 1e9):
                    continue
                best[kk] = c
                nodes.append((*end, d, idx))
                heapq.heappush(queue, (c + 1.5 * hd, c, len(nodes) - 1))
    return None


def clear_ahead(arena, pose, v, w, distance=0.3):
    """Would this command touch something soon? Checks the commanded arc and a
    wider one, as a slipping robot turns less than asked."""
    d = 1 if v > 0 else -1
    for slip in (1.0, 0.7):
        for part in (0.34, 0.67, 1.0):
            if not arena.free(*move(*pose, d, slip * w / abs(v), distance * part), 0.0):
                return False
    return True


class Follower:
    """Pure pursuit along a path, one forward or reverse section at a time."""

    def __init__(self, path, speed, lookahead=0.35):
        self.speed, self.lookahead = speed, lookahead
        self.sections = []
        for i, p in enumerate(path):
            if not self.sections or p[3] != self.sections[-1][-1][3]:
                joint = [(*path[i - 1][:3], p[3])] if i else []
                self.sections.append(joint)
            self.sections[-1].append(p)
        self.sec = self.i = 0
        self.error = 0.0

    def step(self, x, y, yaw):
        """(v, w), or None when the end of the path is reached."""
        while self.sec < len(self.sections):
            s = self.sections[self.sec]
            near = min(range(self.i, min(self.i + 4, len(s))),
                       key=lambda j: math.hypot(s[j][0] - x, s[j][1] - y))
            self.i = near
            ex, ey, ea, d = s[-1]
            travel = ea if d > 0 else ea + math.pi
            past = (x - ex) * math.cos(travel) + (y - ey) * math.sin(travel)
            if near >= len(s) - 2 and past > -0.08:
                self.sec, self.i = self.sec + 1, 0
                continue
            self.error = math.hypot(s[near][0] - x, s[near][1] - y)
            j = near
            while j < len(s) - 1 and math.hypot(s[j][0] - x, s[j][1] - y) < self.lookahead:
                j += 1
            tx, ty = s[j][0], s[j][1]
            if j == len(s) - 1:           # aim past the end to keep the heading steady
                tx, ty = tx + self.lookahead * math.cos(travel), ty + self.lookahead * math.sin(travel)
            alpha = math.atan2(ty - y, tx - x) - (yaw if d > 0 else yaw + math.pi)
            dist = max(math.hypot(tx - x, ty - y), 0.1)
            return d * self.speed, 2 * self.speed * math.sin(alpha) / dist
        return None
