"""Autonomous 2-step reverse recovery, stuck detection, safe pose history, and rear clearance."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Dict, List, Optional, Tuple

from .costmap_astar import (
    CostmapConfig,
    GridMap,
    Waypoint3D,
    heading_aware_astar,
    is_footprint_safe,
    is_path_safe,
    is_turn_safe,
)
from .nav_controller import clamp, normalize_angle, predict_trajectory_safe, smooth_and_resample_path


class RecoveryState(Enum):
    NORMAL_NAVIGATION = 'NORMAL_NAVIGATION'
    CHECK_PROGRESS = 'CHECK_PROGRESS'
    STUCK_DETECTED = 'STUCK_DETECTED'
    STOP_ROBOT = 'STOP_ROBOT'
    CHECK_REAR_CLEARANCE = 'CHECK_REAR_CLEARANCE'
    REVERSE_STEP_1 = 'REVERSE_STEP_1'
    UPDATE_LOCALIZATION_1 = 'UPDATE_LOCALIZATION_1'
    CHECK_REAR_CLEARANCE_2 = 'CHECK_REAR_CLEARANCE_2'
    REVERSE_STEP_2 = 'REVERSE_STEP_2'
    UPDATE_LOCALIZATION_2 = 'UPDATE_LOCALIZATION_2'
    REFRESH_COSTMAP = 'REFRESH_COSTMAP'
    SELECT_ALTERNATIVE_ROUTE = 'SELECT_ALTERNATIVE_ROUTE'
    REPLAN_PATH = 'REPLAN_PATH'
    VALIDATE_PATH = 'VALIDATE_PATH'
    RESUME_NAVIGATION = 'RESUME_NAVIGATION'
    RECOVERY_FAILED = 'RECOVERY_FAILED'
    SAFE_STOP = 'SAFE_STOP'


@dataclass(frozen=True)
class RecoveryConfig:
    progress_timeout_s: float = 3.0
    min_progress_dist_m: float = 0.05
    min_commanded_vel: float = 0.08
    min_commanded_angular_vel: float = 0.05
    max_planning_failures: int = 3
    oscillation_timeout_s: float = 4.0

    reverse_step_distance_m: float = 0.25
    reverse_step_count: int = 2
    reverse_velocity_mps: float = 0.12
    max_reverse_distance_m: float = 0.50
    reverse_pause_duration_s: float = 0.5
    reverse_step_timeout_s: float = 5.0

    max_recovery_attempts: int = 3
    max_total_reverse_distance_m: float = 1.00
    safe_history_max_dist_m: float = 2.0
    braking_clearance_m: float = 0.06
    failed_approach_radius_m: float = 0.45
    failed_approach_penalty: int = 45
    failed_approach_ttl_s: float = 30.0


@dataclass(frozen=True)
class SafePoseEntry:
    x: float
    y: float
    yaw: float
    stamp_sec: float


@dataclass
class FailedApproach:
    x: float
    y: float
    yaw: float
    blocking_id: str
    attempts: int
    stamp_sec: float


class SafePoseHistory:
    """Stores verified collision-free robot poses over the last ~2.0 m of travel."""

    def __init__(self, max_length_m: float = 2.0, min_spacing_m: float = 0.05) -> None:
        self.max_length_m = max_length_m
        self.min_spacing_m = min_spacing_m
        self.entries: List[SafePoseEntry] = []

    def add(self, x: float, y: float, yaw: float, stamp_sec: float, grid: GridMap, cfg: CostmapConfig) -> None:
        if not is_footprint_safe(grid, x, y, yaw, cfg):
            return
        if self.entries:
            last = self.entries[-1]
            if math.hypot(x - last.x, y - last.y) < self.min_spacing_m and abs(normalize_angle(yaw - last.yaw)) < 0.15:
                return
        self.entries.append(SafePoseEntry(x, y, yaw, stamp_sec))
        # Trim to keep approximately max_length_m of travelled history
        total = 0.0
        keep_from = 0
        for i in range(len(self.entries) - 1, 0, -1):
            total += math.hypot(self.entries[i].x - self.entries[i - 1].x, self.entries[i].y - self.entries[i - 1].y)
            if total >= self.max_length_m:
                keep_from = i - 1
                break
        if keep_from > 0:
            self.entries = self.entries[keep_from:]

    def clear(self) -> None:
        self.entries.clear()


class StuckDetector:
    """Detects lack of progress, heading stall, oscillation, and repeated planning failures."""

    def __init__(self, cfg: RecoveryConfig) -> None:
        self.cfg = cfg
        self.anchor_pose: Optional[Tuple[float, float, float]] = None
        self.anchor_time_s: Optional[float] = None
        self.cmd_active_since_s: Optional[float] = None
        self.osc_start_s: Optional[float] = None
        self.last_w_sign: int = 0
        self.sign_switches: int = 0
        self.planning_failures: int = 0
        self.last_blocking_pt: Optional[Tuple[float, float]] = None
        self.same_blocker_hits: int = 0
        self._zero_vx_since_s: Optional[float] = None

    def reset_progress(self, pose: Optional[Tuple[float, float, float]] = None, now_s: Optional[float] = None) -> None:
        self.anchor_pose = pose
        self.anchor_time_s = now_s
        self.cmd_active_since_s = None
        self.osc_start_s = None
        self.last_w_sign = 0
        self.sign_switches = 0
        self._zero_vx_since_s = None

    def record_planning_failure(self, blocker_pt: Optional[Tuple[float, float]] = None) -> None:
        self.planning_failures += 1
        if blocker_pt is not None:
            if self.last_blocking_pt is not None and math.hypot(blocker_pt[0] - self.last_blocking_pt[0], blocker_pt[1] - self.last_blocking_pt[1]) < 0.6:
                self.same_blocker_hits += 1
            else:
                self.last_blocking_pt = blocker_pt
                self.same_blocker_hits = 1

    def reset_planning_failures(self) -> None:
        self.planning_failures = 0
        self.same_blocker_hits = 0

    def update(
        self,
        pose: Tuple[float, float, float],
        cmd_v: float,
        cmd_w: float,
        now_s: float,
        intentional_stop: bool = False,
        wheel_v: Optional[float] = None,
    ) -> Tuple[bool, str]:
        if intentional_stop:
            self.reset_progress(pose, now_s)
            return False, ''

        if self.planning_failures >= self.cfg.max_planning_failures:
            return True, f'Planner failed {self.planning_failures} consecutive times'

        # Track continuous zero-vx oscillation (do NOT reset when cmd_w crosses through 0.0)
        if abs(cmd_v) < 0.02:
            if self._zero_vx_since_s is None and abs(cmd_w) >= 0.05:
                self._zero_vx_since_s = now_s
        else:
            self._zero_vx_since_s = None

        w_sign = 1 if cmd_w > 0.08 else (-1 if cmd_w < -0.08 else 0)
        if w_sign != 0 and self.last_w_sign != 0 and w_sign != self.last_w_sign:
            self.sign_switches += 1
            if self.osc_start_s is None:
                self.osc_start_s = now_s
        if w_sign != 0:
            self.last_w_sign = w_sign

        if self._zero_vx_since_s is not None and self.sign_switches >= 1 and (now_s - self._zero_vx_since_s) >= 2.5:
            return True, 'Oscillating left/right without movement -> reversing up to 0.5 m'

        moving_cmd = (abs(cmd_v) >= self.cfg.min_commanded_vel) or (abs(cmd_w) >= self.cfg.min_commanded_angular_vel)
        if not moving_cmd:
            if self._zero_vx_since_s is None:
                self.reset_progress(pose, now_s)
            return False, ''

        if self.anchor_pose is None or self.anchor_time_s is None:
            self.anchor_pose = pose
            self.anchor_time_s = now_s
            self.cmd_active_since_s = now_s
            return False, ''

        dist_moved = math.hypot(pose[0] - self.anchor_pose[0], pose[1] - self.anchor_pose[1])
        yaw_moved = abs(normalize_angle(pose[2] - self.anchor_pose[2]))

        if dist_moved >= self.cfg.min_progress_dist_m:
            self.anchor_pose = pose
            self.anchor_time_s = now_s
            self.sign_switches = 0
            self.osc_start_s = None
            return False, ''

        # Active monotonic turning (not oscillating left/right) counts as progress
        if yaw_moved >= 0.15 and self.sign_switches < 2:
            self.anchor_pose = pose
            self.anchor_time_s = now_s
            return False, ''

        if self.osc_start_s is not None and self.sign_switches >= 2 and (now_s - self.osc_start_s) >= 2.0:
            return True, 'Left/right steering oscillation without progress'

        elapsed = now_s - self.anchor_time_s
        if elapsed >= self.cfg.progress_timeout_s:
            slip_note = ''
            if wheel_v is not None and abs(wheel_v) > 0.04 and dist_moved < 0.02:
                slip_note = ' (wheel slip suspected: encoders active without EKF progress)'
            return True, f'Insufficient progress ({dist_moved:.3f}m in {elapsed:.1f}s){slip_note}'

        if self.osc_start_s is not None and self.sign_switches >= 4 and (now_s - self.osc_start_s) >= self.cfg.oscillation_timeout_s:
            return True, 'Left/right steering oscillation without progress'

        return False, ''



class SlipAndHoleDetector:
    """Detects tyre-in-hole tilt and linear/angular wheel slip from IMU + encoders + EKF."""

    def __init__(
        self,
        hole_tilt_rad: float = 0.14,
        linear_slip_thresh_mps: float = 0.12,
        angular_slip_thresh_rps: float = 0.55,
        debounce_s: float = 1.00,
        imu_angular_deadband: float = 0.0,
    ) -> None:
        self.hole_tilt_rad = hole_tilt_rad
        self.linear_slip_thresh_mps = linear_slip_thresh_mps
        self.angular_slip_thresh_rps = angular_slip_thresh_rps
        self.debounce_s = debounce_s
        self.imu_angular_deadband = imu_angular_deadband
        self._since_s: Optional[float] = None
        self._last_event: str = 'NONE'

    def reset(self) -> None:
        self._since_s = None
        self._last_event = 'NONE'

    def update(
        self,
        now_s: float,
        cmd_v: float,
        ekf_v: Optional[float],
        ekf_w: Optional[float],
        wheel_v: Optional[float],
        wheel_w: Optional[float],
        imu_roll: Optional[float],
        imu_pitch: Optional[float],
        imu_wz: Optional[float],
        intentional_stop: bool = False,
    ) -> Tuple[bool, str, str]:
        """Return (triggered, event_type, reason) after debounce_s."""
        if intentional_stop:
            self.reset()
            return False, 'NONE', ''

        event = 'NONE'
        reason = ''

        if imu_roll is not None and imu_pitch is not None:
            if abs(imu_roll) >= self.hole_tilt_rad or abs(imu_pitch) >= self.hole_tilt_rad:
                event = 'TYRE_IN_HOLE'
                reason = (
                    f'Tyre stuck/tilted in hole (roll={math.degrees(imu_roll):.1f}deg, '
                    f'pitch={math.degrees(imu_pitch):.1f}deg)'
                )

        if event == 'NONE' and wheel_w is not None and imu_wz is not None:
            imu_wz_clean = 0.0 if abs(imu_wz) <= self.imu_angular_deadband else imu_wz
            if (abs(wheel_w) > 0.15 or abs(imu_wz_clean) > 0.15) and abs(wheel_w - imu_wz_clean) >= self.angular_slip_thresh_rps:
                event = 'WHEEL_SLIP_ANGULAR'
                reason = f'Angular wheel slip (wheel_w={wheel_w:.2f}, imu_wz={imu_wz_clean:.3f} rad/s)'

        if event == 'NONE' and wheel_v is not None and ekf_v is not None and abs(cmd_v) >= 0.08:
            if abs(wheel_v - ekf_v) >= self.linear_slip_thresh_mps:
                event = 'WHEEL_SLIP_LINEAR'
                reason = f'Linear wheel slip (wheel_v={wheel_v:.2f}, ekf_v={ekf_v:.2f} m/s)'

        if event == 'NONE':
            self.reset()
            return False, 'NONE', ''

        if event != self._last_event or self._since_s is None:
            self._last_event = event
            self._since_s = now_s
            return False, event, reason

        if (now_s - self._since_s) >= self.debounce_s:
            return True, event, reason

        return False, event, reason


def nearest_obstacle_distance(grid: GridMap, x: float, y: float, search_radius_m: float = 2.0) -> float:
    """Compute distance from (x, y) to nearest occupied cell (value >= 100) or arena wall."""
    best = min(
        x - grid.origin_x,
        grid.origin_x + grid.width_cells * grid.resolution - x,
        y - grid.origin_y,
        grid.origin_y + grid.height_cells * grid.resolution - y,
    )
    gx0, gy0 = grid.world_to_grid(x, y)
    r_cells = int(math.ceil(search_radius_m / grid.resolution))
    for dy in range(-r_cells, r_cells + 1):
        gy = gy0 + dy
        if not (0 <= gy < grid.height_cells):
            continue
        for dx in range(-r_cells, r_cells + 1):
            gx = gx0 + dx
            if not (0 <= gx < grid.width_cells):
                continue
            if grid.get(gx, gy) >= 100:
                wx, wy = grid.grid_to_world(gx, gy)
                d = math.hypot(wx - x, wy - y)
                if d < best:
                    best = d
    return max(0.0, best)


def verify_rear_clearance(
    pose: Tuple[float, float, float],
    requested_dist_m: float,
    grid: GridMap,
    costmap_cfg: CostmapConfig,
    history: Optional[SafePoseHistory] = None,
    braking_clearance_m: float = 0.06,
    excavated_zones: Optional[List[Tuple[float, float, float]]] = None,
) -> Tuple[bool, float, List[Tuple[float, float, float]], float, str]:
    """
    Check rear swept footprint (with rear conveyor overhang + braking allowance)
    for reversing up to requested_dist_m. Returns (safe_ok, safe_dist, corridor, nearest_rear_d, reason).
    """
    rx, ry, ryaw = pose
    back_ux, back_uy = -math.cos(ryaw), -math.sin(ryaw)
    rear_probe_x = rx + back_ux * costmap_cfg.footprint_extents()[1]
    rear_probe_y = ry + back_uy * costmap_cfg.footprint_extents()[1]
    nearest_rear_d = nearest_obstacle_distance(grid, rear_probe_x, rear_probe_y, search_radius_m=1.5)

    # Check step-by-step along reverse direction (and braking margin)
    sample_step = 0.05
    total_check = requested_dist_m + braking_clearance_m
    n_steps = max(1, int(math.ceil(total_check / sample_step)))
    corridor: List[Tuple[float, float, float]] = [(rx, ry, ryaw)]
    max_safe = 0.0

    for i in range(1, n_steps + 1):
        d = min(total_check, i * sample_step)
        tx = rx + back_ux * d
        ty = ry + back_uy * d
        gx, gy = grid.world_to_grid(tx, ty)
        if not grid.in_bounds(gx, gy):
            return False, max_safe, corridor, nearest_rear_d, 'Arena boundary behind robot'
        if grid.get(gx, gy) == -1:
            return False, max_safe, corridor, nearest_rear_d, 'Unknown ground behind robot'
        if not is_footprint_safe(grid, tx, ty, ryaw, costmap_cfg):
            if d <= 0.08:
                return False, 0.0, corridor, nearest_rear_d, 'Rear obstacle/crater/hole blocks reverse'
            break
        if excavated_zones:
            rear_x = tx + back_ux * costmap_cfg.footprint_extents()[1]
            rear_y = ty + back_uy * costmap_cfg.footprint_extents()[1]
            if any(abs(rear_x - ex) <= er and abs(rear_y - ey) <= er for ex, ey, er in excavated_zones):
                if d <= 0.08:
                    return False, 0.0, corridor, nearest_rear_d, 'Previously excavated hole behind robot'
                break
        if d <= requested_dist_m:
            max_safe = d
            corridor.append((tx, ty, ryaw))

    # Require at least 0.08 m of verified reverse travel
    if max_safe < 0.08:
        return False, max_safe, corridor, nearest_rear_d, 'Insufficient rear clearance (< 0.08 m)'

    return True, min(requested_dist_m, max_safe), corridor, nearest_rear_d, ''


def evaluate_alternative_routes(
    pose: Tuple[float, float, float],
    goal: Tuple[float, float, float],
    grid: GridMap,
    costmap_cfg: CostmapConfig,
    raw_grid: Optional[GridMap] = None,
) -> Tuple[Optional[List[Waypoint3D]], List[List[Waypoint3D]], str]:
    """
    Evaluate alternative recovery route options (left, right, wider turn, reverse-turn, in-place rotation)
    using heading_aware_astar and return (best_smoothed_route, all_candidates, description).
    """
    candidates: List[Tuple[float, List[Waypoint3D], str]] = []

    # Option A/B/D/E: primary heading-aware A* from current EKF pose
    for use_grid, label_prefix in ((grid, 'inflated'), (raw_grid, 'uninflated')):
        if use_grid is None:
            continue
        raw_route = heading_aware_astar(use_grid, pose, goal, costmap_cfg)
        if raw_route is not None:
            sm = smooth_and_resample_path(raw_route, use_grid, costmap_cfg, sample_spacing=0.05)
            if is_path_safe(use_grid, [(w.x, w.y) for w in sm], costmap_cfg):
                cost = sum(math.hypot(sm[i].x - sm[i - 1].x, sm[i].y - sm[i - 1].y) for i in range(1, len(sm)))
                mid_y = sm[len(sm) // 2].y
                side = 'Option A (Left steering)' if mid_y > pose[1] else 'Option B (Right steering)'
                candidates.append((cost, sm, f'{side} [{label_prefix}]'))
                break

    # Option C/E: only check small safe turn-in-place if primary A* failed
    if not candidates:
        rx, ry, ryaw = pose
        for delta, opt_name in ((0.45, 'Option E (Rotate left)'), (-0.45, 'Option E (Rotate right)')):
            nyaw = normalize_angle(ryaw + delta)
            if is_turn_safe(grid, rx, ry, ryaw, nyaw, costmap_cfg):
                r_turn = heading_aware_astar(grid, (rx, ry, nyaw), goal, costmap_cfg)
                if r_turn is not None:
                    sm = smooth_and_resample_path(r_turn, grid, costmap_cfg, sample_spacing=0.05)
                    cost = 0.4 + sum(math.hypot(sm[i].x - sm[i - 1].x, sm[i].y - sm[i - 1].y) for i in range(1, len(sm)))
                    candidates.append((cost, sm, opt_name))
                    break

    if not candidates:
        return None, [], 'No feasible alternative route'

    candidates.sort(key=lambda item: item[0])
    best_cost, best_route, best_desc = candidates[0]
    return best_route, [c[1] for c in candidates], best_desc
