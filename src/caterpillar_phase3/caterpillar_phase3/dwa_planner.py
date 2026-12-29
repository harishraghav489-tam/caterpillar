"""Tracked robot motion model, DWA local trajectory planner, and hysteresis anti-oscillation."""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from .costmap_astar import CELL_OCCUPIED, CELL_UNKNOWN, CostmapConfig, GridMap, Waypoint3D, is_footprint_safe
from .nav_controller import clamp, normalize_angle


@dataclass(frozen=True)
class TrackedRobotModel:
    """Physical parameters & slip constraints for Caterpillar tracked mobile robot."""

    robot_length_m: float = 1.300
    robot_width_m: float = 0.600
    track_width_m: float = 0.539
    max_linear_vel_mps: float = 0.25
    min_safe_forward_vel_mps: float = 0.06
    max_angular_vel_rps: float = 0.45
    max_linear_accel_mps2: float = 0.20
    max_angular_accel_rps2: float = 0.60
    track_slip_factor: float = 0.08  # Effective yaw-rate attenuation under skid-steer slip
    predict_time_s: float = 1.2
    sim_dt_s: float = 0.10


@dataclass(frozen=True)
class DWAWeights:
    """Configurable DWA trajectory scoring weights."""

    obstacle_clearance: float = 1.6
    wall_clearance: float = 1.4
    path_alignment: float = 3.5
    goal_progress: float = 4.0
    smoothness: float = 0.8
    turning_effort: float = 0.15
    velocity_continuity: float = 0.3
    hysteresis_bonus: float = 0.5


@dataclass
class DWATrajectoryResult:
    """Result of DWA evaluation for a single planning cycle."""

    safe_ok: bool
    v_cmd: float
    w_cmd: float
    selected_traj: List[Tuple[float, float, float]]
    candidate_trajs: List[List[Tuple[float, float, float]]]
    avoid_direction: int  # +1 left, -1 right, 0 straight
    min_obstacle_clearance_m: float
    min_wall_clearance_m: float
    compute_time_ms: float


def _fast_step_clearance(grid: GridMap, x: float, y: float, cfg: CostmapConfig) -> Tuple[float, float]:
    """O(1) clearance proxy from navigation_costmap cost + wall distance for rollout scoring."""
    wall_d = min(
        x - cfg.origin_x,
        cfg.origin_x + cfg.arena_length_m - x,
        y - cfg.origin_y,
        cfg.origin_y + cfg.arena_width_m - y,
    )
    gx, gy = grid.world_to_grid(x, y)
    val = grid.get(gx, gy)
    obs_proxy = max(0.0, 1.0 - max(0, val) / 100.0)
    return obs_proxy, max(0.0, wall_d)


def _clearance_metrics(grid: GridMap, x: float, y: float, cfg: CostmapConfig) -> Tuple[float, float]:
    """Return (min_obstacle_clearance_m, min_wall_clearance_m) around robot center."""
    wall_d = min(
        x - cfg.origin_x,
        cfg.origin_x + cfg.arena_length_m - x,
        y - cfg.origin_y,
        cfg.origin_y + cfg.arena_width_m - y,
    )
    gx0, gy0 = grid.world_to_grid(x, y)
    r_cells = int(math.ceil(1.5 / grid.resolution))
    obs_d = 1.5
    for dy in range(-r_cells, r_cells + 1):
        gy = gy0 + dy
        if not (0 <= gy < grid.height_cells):
            continue
        for dx in range(-r_cells, r_cells + 1):
            gx = gx0 + dx
            if not (0 <= gx < grid.width_cells):
                continue
            val = grid.get(gx, gy)
            if val >= CELL_OCCUPIED or (val == CELL_UNKNOWN and not cfg.treat_unknown_as_free_test_mode):
                wx, wy = grid.grid_to_world(gx, gy)
                d = math.hypot(wx - x, wy - y)
                if d < obs_d:
                    obs_d = d
    return max(0.0, obs_d), max(0.0, wall_d)


def _rollout_tracked_footprint(
    pose: Tuple[float, float, float],
    v: float,
    w: float,
    grid: GridMap,
    cfg: CostmapConfig,
    model: TrackedRobotModel,
) -> Tuple[bool, List[Tuple[float, float, float]], float, float]:
    """Predict tracked trajectory (accounting for track slip) and validate full footprint."""
    x, y, theta = pose
    traj: List[Tuple[float, float, float]] = [(x, y, theta)]
    steps = max(1, int(round(model.predict_time_s / model.sim_dt_s)))
    w_eff = w * (1.0 - model.track_slip_factor)
    min_obs = 9.0
    min_wall = 9.0
    start_safe = is_footprint_safe(grid, x, y, theta, cfg)

    for _ in range(steps):
        x = x + v * math.cos(theta) * model.sim_dt_s
        y = y + v * math.sin(theta) * model.sim_dt_s
        theta = normalize_angle(theta + w_eff * model.sim_dt_s)
        traj.append((x, y, theta))

        gx, gy = grid.world_to_grid(x, y)
        if not grid.in_bounds(gx, gy):
            return False, traj, 0.0, 0.0
        if not cfg.treat_unknown_as_free_test_mode and grid.get(gx, gy) == CELL_UNKNOWN:
            return False, traj, 0.0, 0.0

        step_safe = is_footprint_safe(grid, x, y, theta, cfg)
        if start_safe and not step_safe:
            return False, traj, 0.0, 0.0
        if not start_safe and not grid.is_free(gx, gy):
            return False, traj, 0.0, 0.0

        od, wd = _fast_step_clearance(grid, x, y, cfg)
        min_obs = min(min_obs, od)
        min_wall = min(min_wall, wd)

    if not start_safe and not is_footprint_safe(grid, x, y, theta, cfg):
        return False, traj, 0.0, 0.0
    return True, traj, min_obs, min_wall


def pure_pursuit_lookahead(
    pose: Tuple[float, float, float],
    route: List[Waypoint3D],
    current_v: float,
    min_la: float = 0.35,
    max_la: float = 0.85,
) -> Tuple[Tuple[float, float], float]:
    """Compute Pure Pursuit lookahead point and cross-track error from global route."""
    if not route:
        return (pose[0], pose[1]), 0.0
    rx, ry, _ = pose
    closest_i = min(range(len(route)), key=lambda i: math.hypot(route[i].x - rx, route[i].y - ry))
    cte = math.hypot(route[closest_i].x - rx, route[closest_i].y - ry)
    la_d = clamp(abs(current_v) * 1.5, min_la, max_la)
    la_i = closest_i
    for i in range(closest_i, len(route)):
        la_i = i
        if math.hypot(route[i].x - rx, route[i].y - ry) >= la_d:
            break
    return (route[la_i].x, route[la_i].y), cte


def dwa_select_trajectory(
    pose: Tuple[float, float, float],
    current_vel: Tuple[float, float],
    route: List[Waypoint3D],
    goal: Tuple[float, float],
    grid: GridMap,
    cfg: CostmapConfig,
    model: TrackedRobotModel,
    weights: DWAWeights,
    dt: float = 0.10,
    prev_avoid_dir: int = 0,
) -> DWATrajectoryResult:
    """Evaluate dynamic window trajectories coordinated with Pure Pursuit lookahead."""
    import time
    t0 = time.monotonic()

    cur_v, cur_w = current_vel
    la_pt, _ = pure_pursuit_lookahead(pose, route, cur_v)
    desired_yaw = math.atan2(la_pt[1] - pose[1], la_pt[0] - pose[0])
    heading_err = normalize_angle(desired_yaw - pose[2])

    v_min = max(0.0, cur_v - 0.45 * max(dt, 0.15))
    v_max = min(model.max_linear_vel_mps, cur_v + model.max_linear_accel_mps2 * max(dt, 0.15))
    w_min = max(-model.max_angular_vel_rps, cur_w - model.max_angular_accel_rps2 * max(dt, 0.15))
    w_max = min(model.max_angular_vel_rps, cur_w + model.max_angular_accel_rps2 * max(dt, 0.15))

    v_samples = sorted(set([
        clamp(model.min_safe_forward_vel_mps, v_min, v_max),
        clamp(0.5 * (v_min + v_max), model.min_safe_forward_vel_mps, model.max_linear_vel_mps),
        v_max,
        clamp(model.max_linear_vel_mps * 0.7, model.min_safe_forward_vel_mps, model.max_linear_vel_mps),
    ]))
    w_samples = [
        w_min + (w_max - w_min) * (i / 8.0) for i in range(9)
    ] + [clamp(1.2 * heading_err, -model.max_angular_vel_rps, model.max_angular_vel_rps), 0.0]

    best_score = -1e9
    best_res: Optional[Tuple[float, float, List[Tuple[float, float, float]], int, float, float]] = None
    all_trajs: List[List[Tuple[float, float, float]]] = []

    dist_now = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
    for v_try in v_samples:
        for w_try in w_samples:
            if abs(v_try) < 1e-3 and abs(w_try) < 0.10:
                continue
            ok, traj, min_obs, min_wall = _rollout_tracked_footprint(pose, v_try, w_try, grid, cfg, model)
            all_trajs.append(traj)
            if not ok:
                continue

            ex, ey, eyaw = traj[-1]
            # 1. Pure Pursuit lookahead alignment (measure heading error to lookahead at end of rollout)
            la_err = abs(normalize_angle(math.atan2(la_pt[1] - ey, la_pt[0] - ex) - eyaw))
            la_align = 1.0 - (la_err / math.pi)
            # 2. Normalized progress toward goal (or lookahead)
            progress = (dist_now - math.hypot(goal[0] - ex, goal[1] - ey)) / max(model.max_linear_vel_mps * model.predict_time_s, 0.1)
            # 3. Hysteresis to prevent left-right oscillation
            cand_dir = 1 if w_try > 0.06 else (-1 if w_try < -0.06 else 0)
            hyst = weights.hysteresis_bonus if (prev_avoid_dir != 0 and cand_dir == prev_avoid_dir) else 0.0
            # 4. Continuity & turning effort
            cont = -abs(v_try - cur_v) - 0.3 * abs(w_try - cur_w)
            turn_cost = -abs(w_try)
            # 5. Prefer continuous forward motion when safe
            fwd_bonus = 0.6 * (v_try / max(model.max_linear_vel_mps, 0.1)) if v_try >= model.min_safe_forward_vel_mps else -0.35

            score = (
                weights.obstacle_clearance * min(min_obs, 1.0)
                + weights.wall_clearance * min(min_wall, 1.0)
                + weights.path_alignment * la_align
                + weights.goal_progress * progress
                + weights.velocity_continuity * cont
                + weights.turning_effort * turn_cost
                + weights.smoothness * fwd_bonus
                + hyst
            )
            if score > best_score:
                best_score = score
                best_res = (v_try, w_try, traj, cand_dir, min_obs, min_wall)

    ms = (time.monotonic() - t0) * 1000.0
    if best_res is None:
        # Fallback: evaluate slow / in-place turn candidates over a shorter 0.6s horizon
        short_model = TrackedRobotModel(
            robot_length_m=model.robot_length_m, robot_width_m=model.robot_width_m,
            track_width_m=model.track_width_m, max_linear_vel_mps=model.max_linear_vel_mps,
            min_safe_forward_vel_mps=model.min_safe_forward_vel_mps, max_angular_vel_rps=model.max_angular_vel_rps,
            max_linear_accel_mps2=model.max_linear_accel_mps2, max_angular_accel_rps2=model.max_angular_accel_rps2,
            track_slip_factor=model.track_slip_factor, predict_time_s=0.6, sim_dt_s=model.sim_dt_s,
        )
        w_pref = prev_avoid_dir if prev_avoid_dir != 0 else (1 if heading_err >= 0.0 else -1)
        w_order = (0.40 * w_pref, 0.25 * w_pref, -0.25 * w_pref, -0.40 * w_pref)
        for v_fb in (0.06, 0.0):
            for w_fb in w_order:
                ok_fb, tr_fb, mo_fb, mw_fb = _rollout_tracked_footprint(pose, v_fb, w_fb, grid, cfg, short_model)
                if ok_fb:
                    ex, ey, eyaw = tr_fb[-1]
                    fb_score = (1.0 if v_fb > 0.0 else 0.0) + 1.5 * min(mo_fb, 1.0) - math.hypot(la_pt[0] - ex, la_pt[1] - ey) - 0.2 * abs(normalize_angle(math.atan2(la_pt[1] - ey, la_pt[0] - ex) - eyaw))
                    if best_res is None or fb_score > best_score:
                        best_score = fb_score
                        best_res = (v_fb, w_fb, tr_fb, 1 if w_fb > 0 else -1, mo_fb, mw_fb)
            if best_res is not None:
                break
        if best_res is None:
            return DWATrajectoryResult(False, 0.0, 0.0, [pose], all_trajs, 0, 0.0, 0.0, ms)
    v_b, w_b, tr_b, dir_b, _, mw_b = best_res
    mo_b, _ = _clearance_metrics(grid, tr_b[1][0], tr_b[1][1], cfg) if len(tr_b) > 1 else _clearance_metrics(grid, pose[0], pose[1], cfg)
    return DWATrajectoryResult(True, v_b, w_b, tr_b, all_trajs, dir_b, mo_b, mw_b, ms)
