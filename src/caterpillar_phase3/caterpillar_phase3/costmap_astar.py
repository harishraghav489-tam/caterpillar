"""Pure-Python 2D costmap, tight object inflation, acrylic wall bounds, and orientation-aware A*."""

from dataclasses import dataclass
import heapq
import math
from typing import Dict, List, Optional, Tuple


CELL_UNKNOWN = -1
CELL_FREE = 0
CELL_INFLATED = 99
CELL_OCCUPIED = 100


@dataclass(frozen=True)
class Hazard:
    """Represents a detected rock or hole hazard in the map frame."""

    hazard_id: str
    hazard_type: str  # "rock" or "hole"
    center_x: float
    center_y: float
    length: float
    width: float
    frame_id: str = 'map'
    stamp: str = '0.0'


@dataclass(frozen=True)
class InflationBox:
    """Axis-aligned rectangular inflation bounds around a hazard in world coordinates."""

    hazard_id: str
    hazard_type: str
    min_x: float
    max_x: float
    min_y: float
    max_y: float


@dataclass(frozen=True)
class CostmapConfig:
    """Configuration for 2D occupancy grid, acrylic wall bounds, and robot footprint."""

    origin_x: float = -1.3
    origin_y: float = -2.5
    arena_length_m: float = 9.0
    arena_width_m: float = 5.0
    resolution_m: float = 0.10
    robot_length_m: float = 1.20
    robot_width_m: float = 0.50
    safety_clearance_m: float = 0.10
    localization_detection_error_m: float = 0.05
    wall_clearance_m: float = 0.08
    treat_unknown_as_free_test_mode: bool = True


@dataclass
class GridMap:
    """Row-major 2D occupancy grid matching nav_msgs/OccupancyGrid layout."""

    width_cells: int
    height_cells: int
    resolution: float
    origin_x: float
    origin_y: float
    data: List[int]

    def in_bounds(self, gx: int, gy: int) -> bool:
        """Return True if grid cell (gx, gy) is inside the map."""
        return 0 <= gx < self.width_cells and 0 <= gy < self.height_cells

    def index(self, gx: int, gy: int) -> int:
        """Return flat row-major index for cell (gx, gy)."""
        return gy * self.width_cells + gx

    def get(self, gx: int, gy: int) -> int:
        """Return occupancy value at (gx, gy), or CELL_OCCUPIED if out of bounds."""
        if not self.in_bounds(gx, gy):
            return CELL_OCCUPIED
        return self.data[self.index(gx, gy)]

    def set(self, gx: int, gy: int, value: int) -> None:
        """Set occupancy value at (gx, gy) if in bounds."""
        if self.in_bounds(gx, gy):
            self.data[self.index(gx, gy)] = value

    def is_free(self, gx: int, gy: int) -> bool:
        """Return True only when cell is known free (0)."""
        return self.in_bounds(gx, gy) and self.get(gx, gy) == CELL_FREE

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world (x, y) in meters to grid indices (gx, gy)."""
        gx = int(math.floor((x - self.origin_x) / self.resolution))
        gy = int(math.floor((y - self.origin_y) / self.resolution))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """Convert grid indices (gx, gy) to cell-center world coordinates."""
        x = self.origin_x + (gx + 0.5) * self.resolution
        y = self.origin_y + (gy + 0.5) * self.resolution
        return x, y


def compute_robot_turning_radius(length_m: float, width_m: float) -> float:
    """Compute conservative circular turning radius from robot length and width."""
    return math.hypot(length_m / 2.0, width_m / 2.0)


def compute_inflation_margin(cfg: CostmapConfig) -> float:
    """Compute tight rectangular inflation margin around each hazard (clearance + error)."""
    return (
        cfg.safety_clearance_m
        + cfg.localization_detection_error_m
        + (cfg.resolution_m / 2.0)
    )


def _fill_world_rect(
    grid: GridMap,
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    value: int,
    preserve_occupied: bool = False,
) -> None:
    """Fill all grid cells overlapping an axis-aligned world rectangle."""
    gx_min, gy_min = grid.world_to_grid(min_x, min_y)
    gx_max, gy_max = grid.world_to_grid(max_x - 1e-9, max_y - 1e-9)

    gx_min = max(0, gx_min)
    gy_min = max(0, gy_min)
    gx_max = min(grid.width_cells - 1, gx_max)
    gy_max = min(grid.height_cells - 1, gy_max)

    for gy in range(gy_min, gy_max + 1):
        for gx in range(gx_min, gx_max + 1):
            if preserve_occupied and grid.get(gx, gy) == CELL_OCCUPIED:
                continue
            grid.set(gx, gy, value)


def build_costmaps(
    hazards: List[Hazard], cfg: CostmapConfig
) -> Tuple[GridMap, GridMap, List[InflationBox]]:
    """Build separate original and tight-inflated 2D costmaps + acrylic wall borders."""
    width_cells = int(round(cfg.arena_length_m / cfg.resolution_m))
    height_cells = int(round(cfg.arena_width_m / cfg.resolution_m))
    base_value = CELL_FREE if cfg.treat_unknown_as_free_test_mode else CELL_UNKNOWN

    original = GridMap(
        width_cells=width_cells,
        height_cells=height_cells,
        resolution=cfg.resolution_m,
        origin_x=cfg.origin_x,
        origin_y=cfg.origin_y,
        data=[base_value] * (width_cells * height_cells),
    )

    for h in hazards:
        _fill_world_rect(
            original,
            h.center_x - h.length / 2.0,
            h.center_x + h.length / 2.0,
            h.center_y - h.width / 2.0,
            h.center_y + h.width / 2.0,
            CELL_OCCUPIED,
        )

    # Always derive inflated map fresh from original so inflation is never applied twice
    inflated = GridMap(
        width_cells=original.width_cells,
        height_cells=original.height_cells,
        resolution=original.resolution,
        origin_x=original.origin_x,
        origin_y=original.origin_y,
        data=list(original.data),
    )

    # 1. Virtual acrylic wall inflation using half robot width + wall clearance
    # (Full 1.20 m x 0.50 m oriented rectangle is also checked against wall bounds in A*)
    wall_margin = (cfg.robot_width_m / 2.0) + cfg.wall_clearance_m
    x_min = cfg.origin_x
    x_max = cfg.origin_x + cfg.arena_length_m
    y_min = cfg.origin_y
    y_max = cfg.origin_y + cfg.arena_width_m

    _fill_world_rect(inflated, x_min, x_min + wall_margin, y_min, y_max, CELL_INFLATED, True)
    _fill_world_rect(inflated, x_max - wall_margin, x_max, y_min, y_max, CELL_INFLATED, True)
    _fill_world_rect(inflated, x_min, x_max, y_min, y_min + wall_margin, CELL_INFLATED, True)
    _fill_world_rect(inflated, x_min, x_max, y_max - wall_margin, y_max, CELL_INFLATED, True)

    # 2. Tight rectangular inflation box around each detected hazard
    margin = compute_inflation_margin(cfg)
    inflation_boxes: List[InflationBox] = []
    for h in hazards:
        box = InflationBox(
            hazard_id=h.hazard_id,
            hazard_type=h.hazard_type,
            min_x=h.center_x - h.length / 2.0 - margin,
            max_x=h.center_x + h.length / 2.0 + margin,
            min_y=h.center_y - h.width / 2.0 - margin,
            max_y=h.center_y + h.width / 2.0 + margin,
        )
        inflation_boxes.append(box)
        _fill_world_rect(
            inflated,
            box.min_x,
            box.max_x,
            box.min_y,
            box.max_y,
            CELL_INFLATED,
            preserve_occupied=True,
        )

    return original, inflated, inflation_boxes


def is_footprint_safe(
    grid: GridMap,
    x: float,
    y: float,
    yaw: float,
    cfg: Optional[CostmapConfig] = None,
) -> bool:
    """Check full 1.20 m x 0.50 m oriented robot footprint against hazards & acrylic walls."""
    if cfg is None:
        cfg = CostmapConfig(
            origin_x=grid.origin_x,
            origin_y=grid.origin_y,
            arena_length_m=grid.width_cells * grid.resolution,
            arena_width_m=grid.height_cells * grid.resolution,
            resolution_m=grid.resolution,
        )

    hl = cfg.robot_length_m / 2.0
    hw = cfg.robot_width_m / 2.0
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)

    x_min = cfg.origin_x + cfg.wall_clearance_m
    x_max = cfg.origin_x + cfg.arena_length_m - cfg.wall_clearance_m
    y_min = cfg.origin_y + cfg.wall_clearance_m
    y_max = cfg.origin_y + cfg.arena_width_m - cfg.wall_clearance_m

    # Check 4 outer corners against known acrylic arena dimensions
    for lx in (-hl, hl):
        for ly in (-hw, hw):
            wx = x + lx * cos_y - ly * sin_y
            wy = y + lx * sin_y + ly * cos_y
            if not (x_min <= wx <= x_max and y_min <= wy <= y_max):
                return False

    # Sample 5 x 3 points across the full 1.20 m x 0.50 m body against hazard cells
    for i in range(5):
        lx = -hl + (2.0 * hl) * (i / 4.0)
        for j in range(3):
            ly = -hw + (2.0 * hw) * (j / 2.0)
            wx = x + lx * cos_y - ly * sin_y
            wy = y + lx * sin_y + ly * cos_y
            gx, gy = grid.world_to_grid(wx, wy)
            if not grid.is_free(gx, gy):
                return False

    return True


def _nearest_free_start(grid: GridMap, start: Tuple[int, int]) -> Optional[Tuple[int, int]]:
    """If start is slightly inside an inflated margin (not occupied), find nearest free cell."""
    if grid.is_free(*start):
        return start
    if grid.get(*start) == CELL_OCCUPIED:
        return None
    sx, sy = start
    best = None
    best_d2 = 999
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            nx, ny = sx + dx, sy + dy
            if grid.is_free(nx, ny):
                d2 = dx * dx + dy * dy
                if d2 < best_d2:
                    best_d2 = d2
                    best = (nx, ny)
    return best


def is_turn_safe(
    grid: GridMap,
    x: float,
    y: float,
    yaw_from: float,
    yaw_to: float,
    cfg: Optional[CostmapConfig] = None,
) -> bool:
    """Check intermediate angles during a turn so nose/tail never hit walls or hazards."""
    diff = math.atan2(math.sin(yaw_to - yaw_from), math.cos(yaw_to - yaw_from))
    if abs(diff) < 0.15:
        return is_footprint_safe(grid, x, y, yaw_to, cfg)
    steps = max(3, int(math.ceil(abs(diff) / 0.35)))
    for s in range(1, steps + 1):
        yaw = yaw_from + diff * (s / steps)
        if not is_footprint_safe(grid, x, y, yaw, cfg):
            return False
    return True


def astar_plan(
    grid: GridMap,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    cfg: Optional[CostmapConfig] = None,
) -> Optional[List[Tuple[float, float]]]:
    """Plan an 8-connected A* path checking the full oriented robot footprint & walls."""
    raw_start = grid.world_to_grid(*start_xy)
    goal = grid.world_to_grid(*goal_xy)

    if not grid.is_free(*goal):
        return None
    start = _nearest_free_start(grid, raw_start)
    if start is None:
        return None

    neighbors = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (-1, -1, math.sqrt(2.0)),
    ]

    def heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    open_heap: List[Tuple[float, int, Tuple[int, int]]] = []
    counter = 0
    heapq.heappush(open_heap, (heuristic(start, goal), counter, start))
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    g_score: Dict[Tuple[int, int], float] = {start: 0.0}
    closed = set()

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal:
            cells = [current]
            while current in came_from:
                current = came_from[current]
                cells.append(current)
            cells.reverse()
            return [grid.grid_to_world(gx, gy) for gx, gy in cells]

        closed.add(current)
        cx, cy = current
        wx_cur, wy_cur = grid.grid_to_world(cx, cy)
        prev_cell = came_from.get(current)
        prev_yaw = None
        if prev_cell is not None:
            px, py = grid.grid_to_world(*prev_cell)
            prev_yaw = math.atan2(wy_cur - py, wx_cur - px)

        for dx, dy, step_cost in neighbors:
            nx, ny = cx + dx, cy + dy
            if not grid.is_free(nx, ny):
                continue
            # Prevent diagonal corner cutting through occupied/inflated/unknown cells
            if dx != 0 and dy != 0:
                if not (grid.is_free(cx + dx, cy) and grid.is_free(cx, cy + dy)):
                    continue

            wx_nxt, wy_nxt = grid.grid_to_world(nx, ny)
            move_yaw = math.atan2(wy_nxt - wy_cur, wx_nxt - wx_cur)
            mid_x = 0.5 * (wx_cur + wx_nxt)
            mid_y = 0.5 * (wy_cur + wy_nxt)
            if prev_yaw is not None and not is_turn_safe(
                grid, wx_cur, wy_cur, prev_yaw, move_yaw, cfg
            ):
                continue
            if not (
                is_footprint_safe(grid, mid_x, mid_y, move_yaw, cfg)
                and is_footprint_safe(grid, wx_nxt, wy_nxt, move_yaw, cfg)
            ):
                continue

            tentative_g = g_score[current] + step_cost
            nxt = (nx, ny)
            if tentative_g < g_score.get(nxt, float('inf')):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                counter += 1
                f_score = tentative_g + heuristic(nxt, goal)
                heapq.heappush(open_heap, (f_score, counter, nxt))

    return None


def astar_plan_two_tier(
    original_grid: GridMap,
    inflated_grid: GridMap,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    cfg: Optional[CostmapConfig] = None,
) -> Tuple[Optional[List[Tuple[float, float]]], bool]:
    """Use inflation layer in free zones; fall back to uninflated grid in complex areas."""
    path = astar_plan(inflated_grid, start_xy, goal_xy, cfg)
    if path is not None:
        return path, True
    fallback = astar_plan(original_grid, start_xy, goal_xy, cfg)
    return fallback, False


def is_path_safe(
    grid: GridMap,
    path_xy: List[Tuple[float, float]],
    cfg: Optional[CostmapConfig] = None,
) -> bool:
    """Verify every waypoint and segment keeps the full oriented robot footprint safe."""
    if not path_xy:
        return False

    step = max(grid.resolution * 0.5, 0.02)
    for i, (x0, y0) in enumerate(path_xy):
        gx, gy = grid.world_to_grid(x0, y0)
        if not grid.is_free(gx, gy):
            return False
        if i + 1 < len(path_xy):
            x1, y1 = path_xy[i + 1]
            yaw = math.atan2(y1 - y0, x1 - x0)
            mid_x = 0.5 * (x0 + x1)
            mid_y = 0.5 * (y0 + y1)
            if not (
                is_footprint_safe(grid, mid_x, mid_y, yaw, cfg)
                and is_footprint_safe(grid, x1, y1, yaw, cfg)
            ):
                return False
    return True
