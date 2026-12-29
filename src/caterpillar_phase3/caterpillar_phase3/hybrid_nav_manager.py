"""Hybrid Navigation Manager: D435 -> Grid -> A*/D* Lite -> Pure Pursuit -> DWA -> Collision Check."""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

from .costmap_astar import CostmapConfig, GridMap, Waypoint3D, astar_plan, heading_aware_astar, is_path_safe
from .d435_perception import (
    DepthFrame,
    DepthProcessor,
    ZoneObservation,
    update_local_occupancy_from_depth,
)
from .dstar_lite import DStarLitePlanner
from .dwa_planner import (
    DWAWeights,
    TrackedRobotModel,
    dwa_select_trajectory,
    pure_pursuit_lookahead,
)
from .nav_controller import smooth_and_resample_path


@dataclass(frozen=True)
class EKFEstimate:
    """Interface to separately developed EKF localization (encoders + IMU)."""

    x: float
    y: float
    yaw: float
    linear_vel: float
    angular_vel: float
    stamp_sec: float
    frame_id: str = 'map'
    is_valid: bool = True


@dataclass
class NavigationMetrics:
    """Measured performance metrics (never fabricated)."""

    total_path_length_m: float = 0.0
    collisions: int = 0
    min_obstacle_clearance_m: float = 9.0
    min_wall_clearance_m: float = 9.0
    cross_track_errors: List[float] = field(default_factory=list)
    velocities: List[float] = field(default_factory=list)
    replan_times_ms: List[float] = field(default_factory=list)
    dwa_times_ms: List[float] = field(default_factory=list)
    unnecessary_stops: int = 0
    direction_switches: int = 0
    goal_reached: bool = False
    goal_time_s: float = 0.0

    def avg_cte(self) -> float:
        return sum(self.cross_track_errors) / len(self.cross_track_errors) if self.cross_track_errors else 0.0

    def max_cte(self) -> float:
        return max(self.cross_track_errors) if self.cross_track_errors else 0.0

    def avg_vel(self) -> float:
        return sum(self.velocities) / len(self.velocities) if self.velocities else 0.0


class HybridNavigationManager:
    """Coordinates A*, D* Lite, Pure Pursuit, DWA, and strict sensor/EKF validation."""

    def __init__(
        self,
        grid: GridMap,
        costmap_cfg: CostmapConfig,
        depth_processor: Optional[DepthProcessor] = None,
        model: Optional[TrackedRobotModel] = None,
        weights: Optional[DWAWeights] = None,
        max_ekf_age_s: float = 0.50,
        goal_tol_m: float = 0.20,
    ) -> None:
        self.grid = grid
        self.cfg = costmap_cfg
        self.depth_proc = depth_processor
        self.model = model or TrackedRobotModel()
        self.weights = weights or DWAWeights()
        self.max_ekf_age_s = max_ekf_age_s
        self.goal_tol_m = goal_tol_m

        self.dstar = DStarLitePlanner(grid, costmap_cfg)
        self.global_path: List[Waypoint3D] = []
        self.prev_avoid_dir: int = 0
        self.status: str = 'IDLE'
        self.last_error: str = ''
        self.zones: Dict[str, ZoneObservation] = {}
        self.metrics = NavigationMetrics()

    def validate_localization(self, ekf: Optional[EKFEstimate], now_sec: float) -> Tuple[bool, str]:
        if ekf is None or not ekf.is_valid:
            return False, 'LOCALIZATION_UNAVAILABLE'
        if ekf.frame_id != 'map':
            return False, f'LOCALIZATION_FRAME_MISMATCH ({ekf.frame_id})'
        if (now_sec - ekf.stamp_sec) > self.max_ekf_age_s:
            return False, f'LOCALIZATION_STALE (age={now_sec - ekf.stamp_sec:.2f}s)'
        return True, ''

    def plan_initial(self, start_xy: Tuple[float, float], goal_xy: Tuple[float, float], start_yaw: float = 0.0) -> bool:
        """Initial global route using full-footprint heading-aware A* (with D* Lite init)."""
        ha_wps = heading_aware_astar(self.grid, (start_xy[0], start_xy[1], start_yaw), (goal_xy[0], goal_xy[1], None), self.cfg)
        if ha_wps is not None:
            self.global_path = smooth_and_resample_path(ha_wps, self.grid, self.cfg, sample_spacing=0.05)
            _, ms, _ = self.dstar.initialize(start_xy, goal_xy)
            self.metrics.replan_times_ms.append(ms)
            self.status = 'PATH_READY'
            return True

        astar_pts = astar_plan(self.grid, start_xy, goal_xy, self.cfg)
        if astar_pts is not None:
            raw_wps = [
                Waypoint3D(
                    astar_pts[i][0], astar_pts[i][1],
                    math.atan2(astar_pts[min(i + 1, len(astar_pts) - 1)][1] - astar_pts[max(i - 1, 0)][1],
                               astar_pts[min(i + 1, len(astar_pts) - 1)][0] - astar_pts[max(i - 1, 0)][0]),
                    'forward',
                )
                for i in range(len(astar_pts))
            ]
            self.global_path = smooth_and_resample_path(raw_wps, self.grid, self.cfg, sample_spacing=0.05)
            # Also initialize D* Lite for subsequent incremental replanning
            _, ms, _ = self.dstar.initialize(start_xy, goal_xy)
            self.metrics.replan_times_ms.append(ms)
            self.status = 'PATH_READY'
            return True

        path, ms, _ = self.dstar.initialize(start_xy, goal_xy)
        self.metrics.replan_times_ms.append(ms)
        if path is not None:
            self.global_path = smooth_and_resample_path(path, self.grid, self.cfg, sample_spacing=0.05)
            self.status = 'PATH_READY'
            return True

        self.status = 'NO_GLOBAL_PATH'
        self.last_error = 'Initial global path planning failed'
        return False

    def step(
        self,
        ekf: Optional[EKFEstimate],
        goal_xy: Tuple[float, float],
        now_sec: float,
        depth_frame: Optional[DepthFrame] = None,
        require_camera: bool = False,
        dt: float = 0.10,
    ) -> Tuple[float, float, str]:
        """Single navigation cycle -> returns single authoritative (v_cmd, w_cmd, status)."""
        loc_ok, loc_err = self.validate_localization(ekf, now_sec)
        if not loc_ok or ekf is None:
            self.status = 'LOCALIZATION_ERROR'
            self.last_error = loc_err
            return 0.0, 0.0, self.status

        pose = (ekf.x, ekf.y, ekf.yaw)
        if math.hypot(goal_xy[0] - ekf.x, goal_xy[1] - ekf.y) <= self.goal_tol_m:
            self.status = 'GOAL_REACHED'
            self.metrics.goal_reached = True
            self.metrics.goal_time_s = now_sec
            return 0.0, 0.0, self.status

        changed_cells: List[Tuple[int, int]] = []
        if self.depth_proc is not None and (require_camera or depth_frame is not None):
            cam_ok, cam_err, obs_pts, free_pts, zones = self.depth_proc.process(depth_frame, now_sec)
            self.zones = zones
            if not cam_ok:
                self.status = 'CAMERA_ERROR'
                self.last_error = cam_err
                return 0.0, 0.0, self.status
            changed_cells = update_local_occupancy_from_depth(self.grid, pose, obs_pts, free_pts, self.cfg)

        if not self.global_path:
            if not self.plan_initial((ekf.x, ekf.y), goal_xy):
                return 0.0, 0.0, self.status

        # Incremental D* Lite replanning whenever current global path becomes unsafe
        path_pts = [(w.x, w.y) for w in self.global_path]
        if not is_path_safe(self.grid, path_pts, self.cfg):
            new_path, ms, _ = self.dstar.update_and_replan((ekf.x, ekf.y), changed_cells)
            self.metrics.replan_times_ms.append(ms)
            if new_path is not None:
                self.global_path = smooth_and_resample_path(new_path, self.grid, self.cfg, sample_spacing=0.05)
                self.status = 'REPLANNED_DSTAR_LITE'
            else:
                self.status = 'PATH_BLOCKED'
                self.last_error = 'D* Lite found no safe path'
                return 0.0, 0.0, self.status

        _, cte = pure_pursuit_lookahead(pose, self.global_path, ekf.linear_vel)
        self.metrics.cross_track_errors.append(cte)

        dwa = dwa_select_trajectory(
            pose,
            (ekf.linear_vel, ekf.angular_vel),
            self.global_path,
            goal_xy,
            self.grid,
            self.cfg,
            self.model,
            self.weights,
            dt=dt,
            prev_avoid_dir=self.prev_avoid_dir,
        )
        self.metrics.dwa_times_ms.append(dwa.compute_time_ms)

        if not dwa.safe_ok:
            # Trigger incremental D* Lite replan before giving up
            new_path, ms, _ = self.dstar.update_and_replan((ekf.x, ekf.y), changed_cells)
            self.metrics.replan_times_ms.append(ms)
            if new_path is not None:
                self.global_path = smooth_and_resample_path(new_path, self.grid, self.cfg, sample_spacing=0.05)
                dwa = dwa_select_trajectory(
                    pose, (ekf.linear_vel, ekf.angular_vel), self.global_path, goal_xy,
                    self.grid, self.cfg, self.model, self.weights, dt=dt, prev_avoid_dir=self.prev_avoid_dir,
                )

        if not dwa.safe_ok:
            self.status = 'SAFETY_STOP'
            self.last_error = 'No collision-free DWA trajectory available'
            return 0.0, 0.0, self.status

        if self.prev_avoid_dir != 0 and dwa.avoid_direction != 0 and dwa.avoid_direction != self.prev_avoid_dir:
            self.metrics.direction_switches += 1
        if dwa.avoid_direction != 0:
            self.prev_avoid_dir = dwa.avoid_direction

        self.metrics.min_obstacle_clearance_m = min(self.metrics.min_obstacle_clearance_m, dwa.min_obstacle_clearance_m)
        self.metrics.min_wall_clearance_m = min(self.metrics.min_wall_clearance_m, dwa.min_wall_clearance_m)
        self.metrics.velocities.append(dwa.v_cmd)
        if abs(dwa.v_cmd) < 0.01 and abs(dwa.w_cmd) < 0.01:
            self.metrics.unnecessary_stops += 1

        self.status = 'NAVIGATING'
        return dwa.v_cmd, dwa.w_cmd, self.status
