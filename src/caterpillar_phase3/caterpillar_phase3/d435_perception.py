"""Intel RealSense D435 depth processing, 3D->2D projection, and Left/Front/Right zone detection."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

from .costmap_astar import CELL_FREE, CELL_OCCUPIED, CELL_UNKNOWN, CostmapConfig, GridMap


@dataclass(frozen=True)
class CameraIntrinsics:
    """Actual camera intrinsics (must come from CameraInfo or verified calibration)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float = 0.001

    def is_valid(self) -> bool:
        return self.width > 0 and self.height > 0 and self.fx > 0.0 and self.fy > 0.0 and self.depth_scale > 0.0


@dataclass(frozen=True)
class CameraMounting:
    """Camera mounting transform relative to base_link (provisional until measured on robot)."""

    x: float = 0.600
    y: float = 0.000
    z: float = 0.440
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    is_provisional: bool = True


@dataclass(frozen=True)
class DepthFrame:
    """Depth frame container with timestamp and coordinate frame."""

    stamp_sec: float
    frame_id: str
    width: int
    height: int
    depth_m: List[List[float]]  # height x width in metres; <=0 or NaN = invalid
    is_simulated: bool = False


@dataclass(frozen=True)
class ZoneObservation:
    """Obstacle summary for Left, Front, or Right D435 detection zone."""

    zone: str  # 'LEFT' | 'FRONT' | 'RIGHT'
    obstacle_detected: bool
    min_distance_m: float
    rel_x_m: float
    rel_y_m: float
    width_m: float
    height_m: float
    point_count: int


class DepthProcessor:
    """Processes D435 depth frames without inventing missing measurements or free space."""

    def __init__(
        self,
        intrinsics: Optional[CameraIntrinsics],
        mounting: CameraMounting,
        min_range_m: float = 0.15,
        max_range_m: float = 3.50,
        ground_z_threshold_m: float = 0.08,
        max_obstacle_z_m: float = 1.20,
        max_frame_age_s: float = 0.50,
    ) -> None:
        self.intrinsics = intrinsics
        self.mounting = mounting
        self.min_range_m = min_range_m
        self.max_range_m = max_range_m
        self.ground_z_threshold_m = ground_z_threshold_m
        self.max_obstacle_z_m = max_obstacle_z_m
        self.max_frame_age_s = max_frame_age_s

    def validate_frame(self, frame: Optional[DepthFrame], now_sec: float) -> Tuple[bool, str]:
        if self.intrinsics is None or not self.intrinsics.is_valid():
            return False, 'CAMERA_CALIBRATION_MISSING'
        if frame is None:
            return False, 'CAMERA_FRAME_MISSING'
        if (now_sec - frame.stamp_sec) > self.max_frame_age_s:
            return False, f'CAMERA_FRAME_STALE (age={now_sec - frame.stamp_sec:.2f}s)'
        if frame.width != self.intrinsics.width or frame.height != self.intrinsics.height:
            return False, 'CAMERA_DIMENSION_MISMATCH'
        return True, ''

    def _median3x3(self, depth_m: List[List[float]], r: int, c: int, h: int, w: int) -> Optional[float]:
        vals: List[float] = []
        for dr in (-1, 0, 1):
            rr = r + dr
            if not (0 <= rr < h):
                continue
            for dc in (-1, 0, 1):
                cc = c + dc
                if not (0 <= cc < w):
                    continue
                v = depth_m[rr][cc]
                if v is not None and not math.isnan(v) and self.min_range_m <= v <= self.max_range_m:
                    vals.append(v)
        if len(vals) < 3:
            return None
        vals.sort()
        return vals[len(vals) // 2]

    def process(
        self,
        frame: Optional[DepthFrame],
        now_sec: float,
        stride: int = 2,
    ) -> Tuple[bool, str, List[Tuple[float, float, float]], List[Tuple[float, float]], Dict[str, ZoneObservation]]:
        """
        Return (valid, error_reason, obstacle_pts_base, free_ray_pts_base, zones).
        Invalid/missing depth pixels are NEVER treated as free space.
        """
        ok, err = self.validate_frame(frame, now_sec)
        empty_zones = {
            z: ZoneObservation(z, False, float('inf'), 0.0, 0.0, 0.0, 0.0, 0)
            for z in ('LEFT', 'FRONT', 'RIGHT')
        }
        if not ok or frame is None or self.intrinsics is None:
            return False, err, [], [], empty_zones

        intr = self.intrinsics
        obs_pts: List[Tuple[float, float, float]] = []
        free_pts: List[Tuple[float, float]] = []
        zone_pts: Dict[str, List[Tuple[float, float, float]]] = {'LEFT': [], 'FRONT': [], 'RIGHT': []}

        cos_y, sin_y = math.cos(self.mounting.yaw), math.sin(self.mounting.yaw)
        cos_p, sin_p = math.cos(self.mounting.pitch), math.sin(self.mounting.pitch)

        for r in range(0, frame.height, max(1, stride)):
            for c in range(0, frame.width, max(1, stride)):
                d_raw = frame.depth_m[r][c]
                if d_raw is None or math.isnan(d_raw) or d_raw <= 0.0:
                    continue
                d = self._median3x3(frame.depth_m, r, c, frame.height, frame.width)
                if d is None:
                    continue

                # Optical frame: X_opt=right, Y_opt=down, Z_opt=forward
                x_opt = (c - intr.cx) * d / intr.fx
                y_opt = (r - intr.cy) * d / intr.fy
                z_opt = d

                # Optical -> camera_link (REP-103: +X fwd, +Y left, +Z up)
                cx_cam, cy_cam, cz_cam = z_opt, -x_opt, -y_opt

                # Pitch + yaw + translation to base_link
                px_p = cx_cam * cos_p + cz_cam * sin_p
                pz_p = -cx_cam * sin_p + cz_cam * cos_p
                bx = self.mounting.x + px_p * cos_y - cy_cam * sin_y
                by = self.mounting.y + px_p * sin_y + cy_cam * cos_y
                bz = self.mounting.z + pz_p

                # Height relative to ground (base_link is at wheel_radius ~0.11 m above ground)
                z_ground = bz + 0.11
                if z_ground <= self.ground_z_threshold_m:
                    free_pts.append((bx, by))
                elif z_ground <= self.max_obstacle_z_m:
                    obs_pts.append((bx, by, z_ground))
                    bearing = math.atan2(by, bx - self.mounting.x)
                    if bearing > math.radians(15.0):
                        zone_pts['LEFT'].append((bx, by, z_ground))
                    elif bearing < -math.radians(15.0):
                        zone_pts['RIGHT'].append((bx, by, z_ground))
                    else:
                        zone_pts['FRONT'].append((bx, by, z_ground))

        zones: Dict[str, ZoneObservation] = {}
        for z_name, pts in zone_pts.items():
            if not pts:
                zones[z_name] = ZoneObservation(z_name, False, float('inf'), 0.0, 0.0, 0.0, 0.0, 0)
            else:
                nearest = min(pts, key=lambda p: math.hypot(p[0], p[1]))
                ys = [p[1] for p in pts]
                zs = [p[2] for p in pts]
                zones[z_name] = ZoneObservation(
                    zone=z_name,
                    obstacle_detected=True,
                    min_distance_m=math.hypot(nearest[0], nearest[1]),
                    rel_x_m=nearest[0],
                    rel_y_m=nearest[1],
                    width_m=max(ys) - min(ys),
                    height_m=max(zs) - min(zs),
                    point_count=len(pts),
                )

        return True, '', obs_pts, free_pts, zones


def update_local_occupancy_from_depth(
    grid: GridMap,
    robot_pose: Tuple[float, float, float],
    obs_pts_base: List[Tuple[float, float, float]],
    free_pts_base: List[Tuple[float, float]],
    cfg: CostmapConfig,
) -> List[Tuple[int, int]]:
    """
    Project validated D435 free & obstacle points into 2D GridMap.
    Preserves CELL_UNKNOWN (-1) everywhere not explicitly observed.
    Returns list of changed (gx, gy) cells for D* Lite incremental updates.
    """
    rx, ry, ryaw = robot_pose
    cos_y, sin_y = math.cos(ryaw), math.sin(ryaw)
    changed: List[Tuple[int, int]] = []

    for bx, by in free_pts_base:
        wx = rx + bx * cos_y - by * sin_y
        wy = ry + bx * sin_y + by * cos_y
        gx, gy = grid.world_to_grid(wx, wy)
        if grid.in_bounds(gx, gy) and grid.get(gx, gy) == CELL_UNKNOWN:
            grid.set(gx, gy, CELL_FREE)
            changed.append((gx, gy))

    for bx, by, _ in obs_pts_base:
        wx = rx + bx * cos_y - by * sin_y
        wy = ry + bx * sin_y + by * cos_y
        gx, gy = grid.world_to_grid(wx, wy)
        if grid.in_bounds(gx, gy) and grid.get(gx, gy) != CELL_OCCUPIED:
            grid.set(gx, gy, CELL_OCCUPIED)
            changed.append((gx, gy))

    return changed
