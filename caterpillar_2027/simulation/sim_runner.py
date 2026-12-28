"""Top-down 2D simulation of the full Caterpillar 2027 sequence + 100-trial runner."""

from dataclasses import dataclass, field
import math
import os
import random
import sys
from typing import Dict, List, Optional, Tuple
import yaml

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from marker_detection.detect_markers import MarkerObservation  # noqa: E402
from marker_detection.pose_estimator import (  # noqa: E402
    MarkerBoard,
    RoverPose,
    average_pose_frames,
    normalize_angle,
    simulate_camera_observations,
)
from path_planning.planner_adapter import Phase3PlannerAdapter  # noqa: E402


@dataclass
class TrialResult:
    """Outcome of a single end-to-end 2D simulation trial."""

    success: bool
    collisions: int
    wall_hits: int
    berm_error_m: float
    trajectory: List[Tuple[float, float, float]] = field(default_factory=list)
    planned_paths: List[List[Tuple[float, float]]] = field(default_factory=list)
    failure_reason: str = ''


def load_config(config_path: Optional[str] = None) -> Dict:
    """Load master config.yaml."""
    if config_path is None:
        config_path = os.path.join(_ROOT, 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def build_boards(config: Dict) -> Dict[int, MarkerBoard]:
    """Build MarkerBoard dict from config.yaml."""
    boards: Dict[int, MarkerBoard] = {}
    for mid, info in config['markers']['boards'].items():
        boards[int(mid)] = MarkerBoard(
            marker_id=int(mid),
            name=str(info['name']),
            x=float(info['x']),
            y=float(info['y']),
            normal_yaw_rad=float(info['normal_yaw_rad']),
        )
    return boards


def _footprint_hits_wall_or_obstacle(
    pose: RoverPose,
    adapter: Phase3PlannerAdapter,
) -> Tuple[bool, bool]:
    """Check true physical (wall_hit, obstacle_collision) for the 1.50 x 0.75 m rover."""
    hl = adapter.cfg.robot_length_m / 2.0
    hw = adapter.cfg.robot_width_m / 2.0
    cos_h = math.cos(pose.heading_rad)
    sin_h = math.sin(pose.heading_rad)

    x_min = adapter.cfg.origin_x
    x_max = adapter.cfg.origin_x + adapter.cfg.arena_length_m
    y_min = adapter.cfg.origin_y
    y_max = adapter.cfg.origin_y + adapter.cfg.arena_width_m

    wall_hit = False
    obs_hit = False
    for lx in (-hl, 0.0, hl):
        for ly in (-hw, 0.0, hw):
            wx = pose.x + lx * cos_h - ly * sin_h
            wy = pose.y + lx * sin_h + ly * cos_h
            if wx <= x_min or wx >= x_max or wy <= y_min or wy >= y_max:
                wall_hit = True
            gx, gy = adapter.orig_grid.world_to_grid(wx, wy)
            if adapter.orig_grid.get(gx, gy) == 100:
                obs_hit = True
    return wall_hit, obs_hit


def _has_turning_circle_clearance(
    pose: RoverPose,
    adapter: Phase3PlannerAdapter,
    turning_radius_m: float = 0.84,
) -> bool:
    """Verify the 1.68 m turning circle clears the arena walls before turning."""
    x_min = adapter.cfg.origin_x + turning_radius_m
    x_max = adapter.cfg.origin_x + adapter.cfg.arena_length_m - turning_radius_m
    y_min = adapter.cfg.origin_y + turning_radius_m
    y_max = adapter.cfg.origin_y + adapter.cfg.arena_width_m - turning_radius_m
    return x_min <= pose.x <= x_max and y_min <= pose.y <= y_max


def _acquire_marker_pose(
    true_pose: RoverPose,
    boards: Dict[int, MarkerBoard],
    config: Dict,
    adapter: Phase3PlannerAdapter,
    rng: random.Random,
    trajectory: List[Tuple[float, float, float]],
) -> Tuple[RoverPose, Optional[RoverPose], int]:
    """Turn 45 deg, stop, look, repeat until marker found; average 20 frames."""
    cam_cfg = config['rover']['camera']
    hfov = float(cam_cfg['hfov_deg'])
    mx = float(cam_cfg['mount_x_m'])
    my = float(cam_cfg['mount_y_m'])
    n_frames = int(config['markers']['average_frames'])
    step_rad = math.radians(float(config['markers']['turn_step_deg']))
    turning_r = float(config['rover']['turning_circle_diameter_m']) / 2.0

    wall_hits = 0
    pose = true_pose

    # If too close to wall to sweep 1.68 m circle, nudge inward along start-zone safe direction
    if not _has_turning_circle_clearance(pose, adapter, turning_r):
        nx = max(adapter.cfg.origin_x + turning_r + 0.05, min(pose.x, adapter.cfg.origin_x + adapter.cfg.arena_length_m - turning_r - 0.05))
        ny = max(adapter.cfg.origin_y + turning_r + 0.05, min(pose.y, adapter.cfg.origin_y + adapter.cfg.arena_width_m - turning_r - 0.05))
        pose = RoverPose(nx, ny, pose.heading_rad)
        trajectory.append((pose.x, pose.y, pose.heading_rad))

    for _ in range(8):
        obs = simulate_camera_observations(pose, boards, hfov_deg=hfov, camera_mount_x=mx, camera_mount_y=my)
        if obs:
            frames: List[List[MarkerObservation]] = []
            for _ in range(n_frames):
                noisy = [
                    MarkerObservation(
                        marker_id=o.marker_id,
                        distance_m=max(0.15, o.distance_m + rng.gauss(0.0, 0.025)),
                        bearing_rad=o.bearing_rad + rng.gauss(0.0, 0.015),
                        marker_rel_yaw_rad=o.marker_rel_yaw_rad + rng.gauss(0.0, 0.015),
                    )
                    for o in obs
                ]
                frames.append(noisy)
            est = average_pose_frames(frames, boards, mx, my)
            return pose, est, wall_hits

        pose = RoverPose(pose.x, pose.y, normalize_angle(pose.heading_rad + step_rad))
        trajectory.append((pose.x, pose.y, pose.heading_rad))
        wh, _ = _footprint_hits_wall_or_obstacle(pose, adapter)
        if wh:
            wall_hits += 1

    return pose, None, wall_hits


def _follow_path_with_slip(
    true_pose: RoverPose,
    est_pose: RoverPose,
    path_xy: List[Tuple[float, float]],
    adapter: Phase3PlannerAdapter,
    config: Dict,
    rng: random.Random,
    trajectory: List[Tuple[float, float, float]],
) -> Tuple[RoverPose, RoverPose, int, int]:
    """Simulate differential-drive motion along path_xy with wheel slip & pose noise."""
    sim_cfg = config['simulation']
    dt = float(sim_cfg['dt_sec'])
    v_max = float(sim_cfg['max_linear_speed_mps'])
    w_max = float(sim_cfg['max_angular_speed_rps'])
    slip_std = float(sim_cfg['wheel_slip_std'])
    noise_xy = float(sim_cfg['pose_noise_xy_m'])
    noise_yaw = float(sim_cfg['pose_noise_yaw_rad'])

    wall_hits = 0
    collisions = 0
    idx = 0
    max_steps = 800

    for _ in range(max_steps):
        while idx < len(path_xy) - 1:
            if math.hypot(path_xy[idx][0] - est_pose.x, path_xy[idx][1] - est_pose.y) <= 0.15:
                idx += 1
            else:
                break

        tx, ty = path_xy[idx]
        dist = math.hypot(tx - est_pose.x, ty - est_pose.y)
        if idx == len(path_xy) - 1 and dist <= 0.18:
            break

        desired_yaw = math.atan2(ty - est_pose.y, tx - est_pose.x)
        err = normalize_angle(desired_yaw - est_pose.heading_rad)
        w_cmd = max(-w_max, min(w_max, 1.8 * err))
        v_cmd = max(0.0, min(v_max, 0.9 * dist)) if abs(err) < 0.25 else 0.0

        # True motion has wheel slip
        v_true = v_cmd * (1.0 + rng.gauss(0.0, slip_std))
        w_true = w_cmd * (1.0 + rng.gauss(0.0, slip_std))

        new_true_h = normalize_angle(true_pose.heading_rad + w_true * dt)
        new_true_x = true_pose.x + v_true * math.cos(new_true_h) * dt
        new_true_y = true_pose.y + v_true * math.sin(new_true_h) * dt
        true_pose = RoverPose(new_true_x, new_true_y, new_true_h)

        # Odometry estimate drifts slightly relative to true motion
        new_est_h = normalize_angle(est_pose.heading_rad + w_cmd * dt + rng.gauss(0.0, noise_yaw * 0.05))
        new_est_x = est_pose.x + v_cmd * math.cos(new_est_h) * dt + rng.gauss(0.0, noise_xy * 0.05)
        new_est_y = est_pose.y + v_cmd * math.sin(new_est_h) * dt + rng.gauss(0.0, noise_xy * 0.05)
        est_pose = RoverPose(new_est_x, new_est_y, new_est_h)

        trajectory.append((true_pose.x, true_pose.y, true_pose.heading_rad))
        wh, oh = _footprint_hits_wall_or_obstacle(true_pose, adapter)
        if wh:
            wall_hits += 1
        if oh:
            collisions += 1

    return true_pose, est_pose, wall_hits, collisions


def run_single_trial(
    seed: int,
    config: Optional[Dict] = None,
    adapter: Optional[Phase3PlannerAdapter] = None,
) -> TrialResult:
    """Run one full sequence: random start -> markers -> heading 0 -> exc -> re-check -> berm."""
    if config is None:
        config = load_config()
    rng = random.Random(seed)
    if adapter is None:
        adapter = Phase3PlannerAdapter(config)
    boards = build_boards(config)

    # Random start inside start zone (with turning-circle clearance from left/top walls)
    start_x = rng.uniform(0.95, 1.85)
    start_y = rng.uniform(-1.85, -0.95)
    start_h = rng.uniform(-math.pi, math.pi)
    true_pose = RoverPose(start_x, start_y, start_h)

    trajectory: List[Tuple[float, float, float]] = [(true_pose.x, true_pose.y, true_pose.heading_rad)]
    planned_paths: List[List[Tuple[float, float]]] = []
    total_wall_hits = 0
    total_collisions = 0

    # 1. Turn 45 deg, stop, look until marker found; average 20 frames
    true_pose, est_pose, wh = _acquire_marker_pose(
        true_pose, boards, config, adapter, rng, trajectory
    )
    total_wall_hits += wh
    if est_pose is None:
        return TrialResult(False, total_collisions, total_wall_hits, 99.0, trajectory, planned_paths, 'No marker found at start')

    # 2. Turn to heading 0
    delta_h = normalize_angle(0.0 - est_pose.heading_rad)
    true_pose = RoverPose(true_pose.x, true_pose.y, normalize_angle(true_pose.heading_rad + delta_h))
    est_pose = RoverPose(est_pose.x, est_pose.y, 0.0)
    trajectory.append((true_pose.x, true_pose.y, true_pose.heading_rad))

    # 3. Plan & drive to excavation
    exc_cfg = config['zones']['excavation']
    exc_xy = (float(exc_cfg['target_x']), float(exc_cfg['target_y']))
    path_exc, _ = adapter.plan((est_pose.x, est_pose.y), exc_xy)
    if path_exc is None:
        return TrialResult(False, total_collisions, total_wall_hits, 99.0, trajectory, planned_paths, 'No path to excavation')
    planned_paths.append(path_exc)

    true_pose, est_pose, wh, oh = _follow_path_with_slip(
        true_pose, est_pose, path_exc, adapter, config, rng, trajectory
    )
    total_wall_hits += wh
    total_collisions += oh

    # 4. Return toward start zone to re-check a marker
    recheck_xy = (1.6, -1.2)
    path_ret, _ = adapter.plan((est_pose.x, est_pose.y), recheck_xy)
    if path_ret is None:
        return TrialResult(False, total_collisions, total_wall_hits, 99.0, trajectory, planned_paths, 'No return path')
    planned_paths.append(path_ret)

    true_pose, est_pose, wh, oh = _follow_path_with_slip(
        true_pose, est_pose, path_ret, adapter, config, rng, trajectory
    )
    total_wall_hits += wh
    total_collisions += oh

    # Re-check marker to reset accumulated drift
    true_pose, recheck_est, wh = _acquire_marker_pose(
        true_pose, boards, config, adapter, rng, trajectory
    )
    total_wall_hits += wh
    if recheck_est is not None:
        est_pose = recheck_est

    # 5. Plan & drive to berm approach pose (keeps inflated wall margin clear of y=-5.0)
    berm_cfg = config['zones']['berm_target']
    berm_xy = (float(berm_cfg['x']), float(berm_cfg['y']))
    berm_approach = (berm_xy[0] + 0.85, max(berm_xy[1], -3.75))
    path_berm, _ = adapter.plan((est_pose.x, est_pose.y), berm_approach)
    if path_berm is None:
        return TrialResult(False, total_collisions, total_wall_hits, 99.0, trajectory, planned_paths, 'No path to berm')
    planned_paths.append(path_berm)

    true_pose, est_pose, wh, oh = _follow_path_with_slip(
        true_pose, est_pose, path_berm, adapter, config, rng, trajectory
    )
    total_wall_hits += wh
    total_collisions += oh

    berm_err = math.hypot(true_pose.x - berm_approach[0], true_pose.y - berm_approach[1])
    success = (total_collisions == 0 and total_wall_hits == 0 and berm_err <= 0.35)
    return TrialResult(success, total_collisions, total_wall_hits, berm_err, trajectory, planned_paths)


def run_100_trials(num_trials: int = 100) -> Dict:
    """Run num_trials randomized trials and print summary metrics."""
    config = load_config()
    adapter = Phase3PlannerAdapter(config)
    results = [
        run_single_trial(seed=1000 + i, config=config, adapter=adapter)
        for i in range(num_trials)
    ]
    successes = sum(1 for r in results if r.success)
    collisions = sum(r.collisions for r in results)
    wall_hits = sum(r.wall_hits for r in results)
    valid_errs = [r.berm_error_m for r in results if r.berm_error_m < 50.0]
    mean_err = sum(valid_errs) / len(valid_errs) if valid_errs else 99.0
    max_err = max(valid_errs) if valid_errs else 99.0

    summary = {
        'trials': num_trials,
        'success_rate_pct': 100.0 * successes / num_trials,
        'total_collisions': collisions,
        'total_wall_hits': wall_hits,
        'mean_berm_error_m': mean_err,
        'max_berm_error_m': max_err,
    }
    print(
        f"Trials: {num_trials} | Success Rate: {summary['success_rate_pct']:.1f}% | "
        f"Collisions: {collisions} | Wall Hits: {wall_hits} | "
        f"Mean Berm Error: {mean_err:.3f} m | Max Berm Error: {max_err:.3f} m"
    )
    return summary


if __name__ == '__main__':
    run_100_trials(100)
