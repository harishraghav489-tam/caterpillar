"""Path smoothing, Regulated Pure Pursuit, and predictive collision checking."""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from .costmap_astar import CostmapConfig, GridMap, Waypoint3D, is_footprint_safe


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


@dataclass(frozen=True)
class SmoothControllerConfig:
    """Parameters for Regulated Pure Pursuit, acceleration limits, and rollout."""

    controller_frequency: float = 30.0
    min_linear_vel: float = 0.0
    max_linear_vel: float = 0.25
    max_reverse_vel: float = 0.10
    min_angular_vel: float = 0.0
    max_angular_vel: float = 0.45
    min_lookahead_m: float = 0.35
    max_lookahead_m: float = 0.80
    lookahead_time_s: float = 1.5
    max_lin_accel: float = 0.20
    max_lin_decel: float = 0.40
    max_ang_accel: float = 0.60
    goal_pos_tol_m: float = 0.05
    goal_yaw_tol_rad: float = math.radians(3.0)
    system_latency_s: float = 0.10
    safety_margin_m: float = 0.10
    prediction_horizon_s: float = 1.5


def stopping_distance(vel: float, cfg: SmoothControllerConfig) -> float:
    """Compute required stopping clearance: v * latency + v^2 / (2*a_decel) + safety."""
    v = abs(vel)
    return v * cfg.system_latency_s + (v * v) / (2.0 * max(cfg.max_lin_decel, 0.05)) + cfg.safety_margin_m


def _segment_footprint_safe(
    grid: GridMap,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    costmap_cfg: CostmapConfig,
    sample_step: float = 0.05,
) -> bool:
    """Check full rotated robot footprint every 0.05 m along segment p0 -> p1."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-5:
        return True
    yaw = math.atan2(dy, dx)
    n = max(1, int(math.ceil(dist / sample_step)))
    for i in range(n + 1):
        t = i / n
        if not is_footprint_safe(grid, p0[0] + t * dx, p0[1] + t * dy, yaw, costmap_cfg):
            return False
    return True


def smooth_and_resample_path(
    raw_route: List[Waypoint3D],
    grid: GridMap,
    costmap_cfg: CostmapConfig,
    sample_spacing: float = 0.05,
) -> List[Waypoint3D]:
    """Collision-checked line-of-sight pruning + 0.05 m resampling."""
    if len(raw_route) <= 2:
        return list(raw_route)

    # Split into contiguous same-direction segments so forward/reverse transitions stay intact
    segments: List[List[Waypoint3D]] = [[raw_route[0]]]
    for wp in raw_route[1:]:
        if wp.direction == segments[-1][-1].direction:
            segments[-1].append(wp)
        else:
            segments.append([segments[-1][-1], wp])

    smoothed: List[Waypoint3D] = []
    for seg in segments:
        # Line-of-sight shortcutting validated with full swept footprint
        pruned: List[Waypoint3D] = [seg[0]]
        i = 0
        while i < len(seg) - 1:
            chosen = i + 1
            for j in range(len(seg) - 1, i + 1, -1):
                if _segment_footprint_safe(grid, (seg[i].x, seg[i].y), (seg[j].x, seg[j].y), costmap_cfg):
                    chosen = j
                    break
            pruned.append(seg[chosen])
            i = chosen

        # Resample at sample_spacing (0.05 m)
        for k in range(len(pruned) - 1):
            a, b = pruned[k], pruned[k + 1]
            dist = math.hypot(b.x - a.x, b.y - a.y)
            n = max(1, int(math.ceil(dist / sample_spacing)))
            seg_yaw = math.atan2(b.y - a.y, b.x - a.x) if dist > 1e-4 else b.yaw
            if a.direction == 'reverse':
                seg_yaw = normalize_angle(seg_yaw + math.pi)
            for s in range(n):
                t = s / n
                wx = a.x + t * (b.x - a.x)
                wy = a.y + t * (b.y - a.y)
                if not smoothed or math.hypot(wx - smoothed[-1].x, wy - smoothed[-1].y) >= 0.02:
                    smoothed.append(Waypoint3D(wx, wy, seg_yaw, b.direction))
        if not smoothed or math.hypot(pruned[-1].x - smoothed[-1].x, pruned[-1].y - smoothed[-1].y) >= 0.01:
            smoothed.append(pruned[-1])

    return smoothed


def predict_trajectory_safe(
    pose: Tuple[float, float, float],
    v: float,
    w: float,
    grid: GridMap,
    costmap_cfg: CostmapConfig,
    horizon_s: float = 1.5,
    dt: float = 0.10,
) -> Tuple[bool, List[Tuple[float, float, float]]]:
    """Roll out diff-drive kinematics over horizon_s and check every intermediate footprint."""
    x, y, theta = pose
    traj: List[Tuple[float, float, float]] = [(x, y, theta)]
    start_safe = is_footprint_safe(grid, x, y, theta, costmap_cfg)
    steps = max(1, int(round(horizon_s / dt)))
    escaped = False
    for _ in range(steps):
        x = x + v * math.cos(theta) * dt
        y = y + v * math.sin(theta) * dt
        theta = normalize_angle(theta + w * dt)
        traj.append((x, y, theta))
        step_safe = is_footprint_safe(grid, x, y, theta, costmap_cfg)
        if start_safe:
            if not step_safe:
                return False, traj
        else:
            # Currently clipping an inflation edge: keep center free and allow escaping to safe pose
            if not grid.is_free(*grid.world_to_grid(x, y)):
                return False, traj
            if step_safe:
                escaped = True
    if not start_safe:
        return escaped or is_footprint_safe(grid, x, y, theta, costmap_cfg), traj
    return True, traj


def regulated_pure_pursuit_step(
    pose: Tuple[float, float, float],
    prev_cmd: Tuple[float, float],
    route: List[Waypoint3D],
    grid: GridMap,
    costmap_cfg: CostmapConfig,
    ctrl_cfg: SmoothControllerConfig,
    dt: float,
) -> Tuple[float, float, Tuple[float, float], float, List[Tuple[float, float, float]], bool]:
    """Compute simultaneous (v, w), lookahead point, curvature, predicted traj, and safe_ok."""
    if not route:
        return 0.0, 0.0, (pose[0], pose[1]), 0.0, [], False

    rx, ry, ryaw = pose
    prev_v, prev_w = prev_cmd

    # 1. Closest waypoint on route
    closest_idx = min(
        range(len(route)),
        key=lambda i: math.hypot(route[i].x - rx, route[i].y - ry),
    )

    # 2. Adaptive lookahead distance
    lookahead_d = clamp(
        abs(prev_v) * ctrl_cfg.lookahead_time_s,
        ctrl_cfg.min_lookahead_m,
        ctrl_cfg.max_lookahead_m,
    )

    # 3. Select forward lookahead point along same-direction segment
    target_dir = route[closest_idx].direction
    la_idx = closest_idx
    for i in range(closest_idx, len(route)):
        if route[i].direction != target_dir:
            break
        la_idx = i
        if math.hypot(route[i].x - rx, route[i].y - ry) >= lookahead_d:
            break

    lx, ly = route[la_idx].x, route[la_idx].y

    # 4. Transform lookahead into base_link (+X forward, +Y left)
    dx, dy = lx - rx, ly - ry
    cos_y, sin_y = math.cos(ryaw), math.sin(ryaw)
    bx = dx * cos_y + dy * sin_y
    by = -dx * sin_y + dy * cos_y
    l_sq = max(bx * bx + by * by, 1e-4)

    is_rev = (target_dir == 'reverse')
    heading_to_la = math.atan2(by, bx)
    if is_rev:
        heading_to_la = normalize_angle(heading_to_la + math.pi)

    # Large heading correction (> ~66 deg): prefer a tight simultaneous forward-turn arc if safe, else rotate in place
    if abs(heading_to_la) > 1.15:
        w_turn = clamp(1.2 * heading_to_la, -ctrl_cfg.max_angular_vel, ctrl_cfg.max_angular_vel)
        if ctrl_cfg.min_angular_vel > 0.0 and abs(w_turn) < ctrl_cfg.min_angular_vel:
            w_turn = math.copysign(min(ctrl_cfg.min_angular_vel, ctrl_cfg.max_angular_vel), w_turn)
        v_arc = -0.08 if is_rev else max(0.12, ctrl_cfg.min_linear_vel)
        ok_arc, _ = predict_trajectory_safe(pose, v_arc, w_turn, grid, costmap_cfg, horizon_s=0.40)
        if ok_arc:
            v_raw = v_arc
            w_raw = w_turn
            curvature = w_turn / v_arc
        else:
            w_raw = w_turn
            v_raw = 0.0
            curvature = 0.0
    else:
        bx_eff = -bx if is_rev else bx
        by_eff = -by if is_rev else by
        curvature = (2.0 * by_eff) / max(l_sq, 0.05)
        max_spd = ctrl_cfg.max_reverse_vel if is_rev else ctrl_cfg.max_linear_vel
        # Curvature-regulated linear speed
        curv_scale = 1.0 / (1.0 + 1.5 * abs(curvature))
        dist_goal = math.hypot(route[-1].x - rx, route[-1].y - ry)
        goal_scale = clamp(dist_goal / 0.50, 0.25, 1.0)
        v_mag = max_spd * curv_scale * goal_scale
        if not is_rev and ctrl_cfg.min_linear_vel > 0.0 and dist_goal > 0.25:
            v_mag = clamp(v_mag, min(ctrl_cfg.min_linear_vel, max_spd), max_spd)
        v_raw = -v_mag if is_rev else v_mag
        w_raw = clamp(abs(v_raw) * curvature * (-1.0 if is_rev else 1.0), -ctrl_cfg.max_angular_vel, ctrl_cfg.max_angular_vel)
        if ctrl_cfg.min_angular_vel > 0.0 and abs(w_raw) > 0.02 and abs(w_raw) < ctrl_cfg.min_angular_vel:
            w_raw = math.copysign(min(ctrl_cfg.min_angular_vel, ctrl_cfg.max_angular_vel), w_raw)

    # 5. Apply acceleration / deceleration limits
    dv_max = (ctrl_cfg.max_lin_accel if abs(v_raw) >= abs(prev_v) else ctrl_cfg.max_lin_decel) * dt
    v_cmd = clamp(v_raw, prev_v - dv_max, prev_v + dv_max)
    dw_max = ctrl_cfg.max_ang_accel * dt
    w_cmd = clamp(w_raw, prev_w - dw_max, prev_w + dw_max)

    # 6. Predictive collision check over stopping-distance horizon (0.65..1.00 s)
    horizon = clamp(stopping_distance(v_cmd, ctrl_cfg) / max(abs(v_cmd), 0.15), 0.65, 1.00)
    safe_ok, traj = predict_trajectory_safe(pose, v_cmd, w_cmd, grid, costmap_cfg, horizon_s=horizon)
    if not safe_ok:
        w_turn = clamp(1.2 * heading_to_la, -ctrl_cfg.max_angular_vel, ctrl_cfg.max_angular_vel)
        if abs(w_turn) < 0.15:
            w_turn = 0.30 if heading_to_la >= 0.0 else -0.30
        candidates = (
            (v_cmd * 0.5, w_cmd),
            (v_cmd * 0.25, w_cmd),
            (v_cmd * 0.5, 0.0),
            (0.0, w_turn),
            (0.0, -w_turn),
        )
        for v_try, w_try in candidates:
            if abs(v_try) < 1e-4 and abs(w_try) < 1e-4:
                continue
            h_try = 0.25 if abs(v_try) < 1e-4 else 0.35
            ok_try, traj_try = predict_trajectory_safe(pose, v_try, w_try, grid, costmap_cfg, horizon_s=h_try)
            if ok_try:
                return v_try, w_try, (lx, ly), curvature, traj_try, True
        return 0.0, 0.0, (lx, ly), curvature, traj, False

    return v_cmd, w_cmd, (lx, ly), curvature, traj, safe_ok
