"""8-layer 180x100 costmap, rectangular inflation, and 32-bin heading-aware A*."""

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
    """Represents a detected rock, crater/hole, or dynamic hazard in the map frame."""

    hazard_id: str
    hazard_type: str  # "rock" or "hole" / "crater"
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
    """Configuration for 180x100 occupancy grid, acrylic walls, and asymmetric robot."""

    origin_x: float = 0.0
    origin_y: float = -5.0
    arena_length_m: float = 9.0
    arena_width_m: float = 5.0
    resolution_m: float = 0.05
    robot_length_m: float = 1.300
    robot_width_m: float = 0.600
    front_overhang_m: Optional[float] = 0.650
    rear_overhang_m: Optional[float] = 0.950
    left_extent_m: Optional[float] = 0.420
    right_extent_m: Optional[float] = 0.300
    safety_clearance_m: float = 0.10
    localization_detection_error_m: float = 0.10
    wall_clearance_m: float = 0.08
    heading_bins: int = 32
    treat_unknown_as_free_test_mode: bool = True

    def footprint_extents(self) -> Tuple[float, float, float, float]:
        """Return (front_overhang, rear_overhang, left_extent, right_extent) from base_link."""
        front = self.front_overhang_m if self.front_overhang_m is not None else self.robot_length_m / 2.0
        rear = self.rear_overhang_m if self.rear_overhang_m is not None else self.robot_length_m / 2.0
        left = self.left_extent_m if self.left_extent_m is not None else self.robot_width_m / 2.0
        right = self.right_extent_m if self.right_extent_m is not None else self.robot_width_m / 2.0
        return front, rear, left, right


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
        """Return True only when cell is known free (or low traversal cost < 99)."""
        if not self.in_bounds(gx, gy):
            return False
        val = self.get(gx, gy)
        return 0 <= val < CELL_INFLATED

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


@dataclass
class CostmapLayers:
    """Separate costmap layers for arena, rocks, craters, inflation, and navigation."""

    arena_map: GridMap
    rock_layer: GridMap
    crater_layer: GridMap
    obstacle_map: GridMap
    inflated_costmap: GridMap
    navigation_costmap: GridMap
    inflation_boxes: List[InflationBox]


@dataclass(frozen=True)
class Waypoint3D:
    """Planned state with (x, y, yaw_rad, direction='forward'|'reverse')."""

    x: float
    y: float
    yaw: float
    direction: str = 'forward'


def compute_robot_turning_radius(length_m: float, width_m: float) -> float:
    """Compute circumscribed turning radius from robot length and width."""
    return math.hypot(length_m / 2.0, width_m / 2.0)


def compute_inflation_margin(cfg: CostmapConfig) -> float:
    """Compute rectangular inflation margin around each rock and crater."""
    return (
        cfg.safety_clearance_m
        + cfg.localization_detection_error_m
        + (cfg.resolution_m / 2.0)
    )


def _blank_grid(cfg: CostmapConfig, fill: int) -> GridMap:
    w = int(round(cfg.arena_length_m / cfg.resolution_m))
    h = int(round(cfg.arena_width_m / cfg.resolution_m))
    return GridMap(w, h, cfg.resolution_m, cfg.origin_x, cfg.origin_y, [fill] * (w * h))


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


def build_costmap_layers(
    hazards: List[Hazard],
    cfg: CostmapConfig,
    excavated_zones: Optional[List[Tuple[float, float, float]]] = None,
    deposited_sand: Optional[List[Tuple[float, float, float]]] = None,
) -> CostmapLayers:
    """Build all separate 180x100 costmap layers without double-inflating."""
    base_val = CELL_FREE if cfg.treat_unknown_as_free_test_mode else CELL_UNKNOWN
    arena_map = _blank_grid(cfg, base_val)
    rock_layer = _blank_grid(cfg, CELL_FREE)
    crater_layer = _blank_grid(cfg, CELL_FREE)
    obstacle_map = _blank_grid(cfg, base_val)

    # Static arena boundary cells (1-cell perimeter)
    x_min, x_max = cfg.origin_x, cfg.origin_x + cfg.arena_length_m
    y_min, y_max = cfg.origin_y, cfg.origin_y + cfg.arena_width_m
    _fill_world_rect(arena_map, x_min, x_min + cfg.resolution_m, y_min, y_max, CELL_OCCUPIED)
    _fill_world_rect(arena_map, x_max - cfg.resolution_m, x_max, y_min, y_max, CELL_OCCUPIED)
    _fill_world_rect(arena_map, x_min, x_max, y_min, y_min + cfg.resolution_m, CELL_OCCUPIED)
    _fill_world_rect(arena_map, x_min, x_max, y_max - cfg.resolution_m, y_max, CELL_OCCUPIED)

    for h in hazards:
        args = (
            h.center_x - h.length / 2.0,
            h.center_x + h.length / 2.0,
            h.center_y - h.width / 2.0,
            h.center_y + h.width / 2.0,
            CELL_OCCUPIED,
        )
        if h.hazard_type == 'rock':
            _fill_world_rect(rock_layer, *args)
        else:
            _fill_world_rect(crater_layer, *args)
        _fill_world_rect(obstacle_map, *args)

    # Previously excavated ground & deposited sand layers
    for ex, ey, er in (excavated_zones or []):
        _fill_world_rect(obstacle_map, ex - er, ex + er, ey - er, ey + er, 40, True)
    for sx, sy, sr in (deposited_sand or []):
        _fill_world_rect(obstacle_map, sx - sr, sx + sr, sy - sr, sy + sr, 60, True)

    inflated_costmap = GridMap(
        obstacle_map.width_cells, obstacle_map.height_cells,
        obstacle_map.resolution, obstacle_map.origin_x, obstacle_map.origin_y,
        list(obstacle_map.data),
    )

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
            inflated_costmap, box.min_x, box.max_x, box.min_y, box.max_y,
            CELL_INFLATED, preserve_occupied=True,
        )

    # Traversal cost layer (1..60 proximity cost near inflated boxes) -> navigation_costmap
    navigation_costmap = GridMap(
        inflated_costmap.width_cells, inflated_costmap.height_cells,
        inflated_costmap.resolution, inflated_costmap.origin_x, inflated_costmap.origin_y,
        list(inflated_costmap.data),
    )
    prox_margin = margin + 0.25
    for h in hazards:
        gx0, gy0 = navigation_costmap.world_to_grid(h.center_x - h.length / 2.0 - prox_margin, h.center_y - h.width / 2.0 - prox_margin)
        gx1, gy1 = navigation_costmap.world_to_grid(h.center_x + h.length / 2.0 + prox_margin, h.center_y + h.width / 2.0 + prox_margin)
        for gy in range(max(0, gy0), min(navigation_costmap.height_cells, gy1 + 1)):
            for gx in range(max(0, gx0), min(navigation_costmap.width_cells, gx1 + 1)):
                if navigation_costmap.get(gx, gy) == CELL_FREE:
                    navigation_costmap.set(gx, gy, 35)

    return CostmapLayers(
        arena_map=arena_map,
        rock_layer=rock_layer,
        crater_layer=crater_layer,
        obstacle_map=obstacle_map,
        inflated_costmap=inflated_costmap,
        navigation_costmap=navigation_costmap,
        inflation_boxes=inflation_boxes,
    )


def build_costmaps(
    hazards: List[Hazard], cfg: CostmapConfig
) -> Tuple[GridMap, GridMap, List[InflationBox]]:
    """Compatibility wrapper returning (original_grid, inflated_grid, inflation_boxes)."""
    layers = build_costmap_layers(hazards, cfg)
    return layers.obstacle_map, layers.inflated_costmap, layers.inflation_boxes


def is_footprint_safe(
    grid: GridMap,
    x: float,
    y: float,
    yaw: float,
    cfg: Optional[CostmapConfig] = None,
) -> bool:
    """Check full asymmetric oriented robot footprint against hazards & arena bounds."""
    if cfg is None:
        cfg = CostmapConfig(
            origin_x=grid.origin_x,
            origin_y=grid.origin_y,
            arena_length_m=grid.width_cells * grid.resolution,
            arena_width_m=grid.height_cells * grid.resolution,
            resolution_m=grid.resolution,
        )

    front_ext, rear_ext, left_ext, right_ext = cfg.footprint_extents()
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)

    x_min = cfg.origin_x + cfg.wall_clearance_m
    x_max = cfg.origin_x + cfg.arena_length_m - cfg.wall_clearance_m
    y_min = cfg.origin_y + cfg.wall_clearance_m
    y_max = cfg.origin_y + cfg.arena_width_m - cfg.wall_clearance_m

    for lx in (-rear_ext, front_ext):
        for ly in (-right_ext, left_ext):
            wx = x + lx * cos_y - ly * sin_y
            wy = y + lx * sin_y + ly * cos_y
            if not (x_min <= wx <= x_max and y_min <= wy <= y_max):
                return False

    for i in range(5):
        lx = -rear_ext + (front_ext + rear_ext) * (i / 4.0)
        for j in range(3):
            ly = -right_ext + (left_ext + right_ext) * (j / 2.0)
            wx = x + lx * cos_y - ly * sin_y
            wy = y + lx * sin_y + ly * cos_y
            gx, gy = grid.world_to_grid(wx, wy)
            if not grid.is_free(gx, gy):
                return False
    return True


def is_turn_safe(
    grid: GridMap,
    x: float,
    y: float,
    yaw_from: float,
    yaw_to: float,
    cfg: Optional[CostmapConfig] = None,
) -> bool:
    """Check intermediate orientations during rotation so overhangs never hit obstacles/walls."""
    diff = math.atan2(math.sin(yaw_to - yaw_from), math.cos(yaw_to - yaw_from))
    steps = max(2, int(math.ceil(abs(diff) / 0.25)))
    for s in range(1, steps + 1):
        yaw = yaw_from + diff * (s / steps)
        if not is_footprint_safe(grid, x, y, yaw, cfg):
            return False
    return True


def _yaw_to_bin(yaw: float, bins: int) -> int:
    wrapped = yaw % (2.0 * math.pi)
    return int(round(wrapped / (2.0 * math.pi) * bins)) % bins


def _bin_to_yaw(b: int, bins: int) -> float:
    return (b % bins) * (2.0 * math.pi / bins)


def heading_aware_astar(
    grid: GridMap,
    start_pose: Tuple[float, float, float],
    goal_pose: Tuple[float, float, Optional[float]],
    cfg: Optional[CostmapConfig] = None,
) -> Optional[List[Waypoint3D]]:
    """32-bin heading-aware A* supporting forward, reverse, curves, and in-place turns."""
    if cfg is None:
        cfg = CostmapConfig(
            origin_x=grid.origin_x,
            origin_y=grid.origin_y,
            arena_length_m=grid.width_cells * grid.resolution,
            arena_width_m=grid.height_cells * grid.resolution,
            resolution_m=grid.resolution,
        )

    bins = cfg.heading_bins
    sx, sy, syaw = start_pose
    gx_goal, gy_goal, goal_yaw = goal_pose

    if not is_footprint_safe(grid, sx, sy, syaw, cfg):
        # Allow escaping if only an overhang/corner clips an inflation cell while center is free
        scx, scy = grid.world_to_grid(sx, sy)
        if not grid.is_free(scx, scy):
            return None
    if goal_yaw is not None and not is_footprint_safe(grid, gx_goal, gy_goal, goal_yaw, cfg):
        return None
    goal_cell = grid.world_to_grid(gx_goal, gy_goal)
    if not grid.is_free(*goal_cell):
        return None

    # Use 0.15 m planning lattice with weighted heuristic for fast & accurate Hybrid A*
    step = 0.15
    start_state = (round(sx / step), round(sy / step), _yaw_to_bin(syaw, bins), 1)

    def state_to_xy(ix: int, iy: int) -> Tuple[float, float]:
        return ix * step, iy * step

    def goal_reached(ix: int, iy: int, b: int) -> bool:
        wx, wy = state_to_xy(ix, iy)
        if math.hypot(wx - gx_goal, wy - gy_goal) > 0.22:
            return False
        if goal_yaw is None:
            return True
        dyaw = abs(math.atan2(math.sin(_bin_to_yaw(b, bins) - goal_yaw), math.cos(_bin_to_yaw(b, bins) - goal_yaw)))
        return dyaw <= (2.0 * math.pi / bins) * 1.6

    # Motion primitives: (step_sign, d_bin, turn_penalty, reverse_penalty)
    primitives = [
        (1, 0, 0.0, 0.0),     # forward straight
        (1, 1, 0.06, 0.0),    # forward slight left
        (1, -1, 0.06, 0.0),   # forward slight right
        (1, 2, 0.14, 0.0),    # forward curve left
        (1, -2, 0.14, 0.0),   # forward curve right
        (-1, 0, 0.0, 0.35),   # reverse straight
        (-1, 1, 0.08, 0.40),  # reverse left
        (-1, -1, 0.08, 0.40), # reverse right
        (0, 2, 0.25, 0.0),    # in-place turn left
        (0, -2, 0.25, 0.0),   # in-place turn right
    ]

    open_heap: List[Tuple[float, int, Tuple[int, int, int, int]]] = []
    counter = 0
    h0 = math.hypot(gx_goal - sx, gy_goal - sy)
    heapq.heappush(open_heap, (h0, counter, start_state))
    came_from: Dict[Tuple[int, int, int, int], Tuple[Tuple[int, int, int, int], str]] = {}
    g_score: Dict[Tuple[int, int, int, int], float] = {start_state: 0.0}
    closed = set()
    max_expansions = 35000

    while open_heap and len(closed) < max_expansions:
        _, _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        ix, iy, ib, cur_dir = cur
        if goal_reached(ix, iy, ib):
            route: List[Waypoint3D] = []
            node = cur
            while node in came_from:
                prev, d_str = came_from[node]
                wx, wy = state_to_xy(node[0], node[1])
                route.append(Waypoint3D(wx, wy, _bin_to_yaw(node[2], bins), d_str))
                node = prev
            route.append(Waypoint3D(sx, sy, syaw, 'forward'))
            route.reverse()
            return route

        closed.add(cur)
        cx, cy = state_to_xy(ix, iy)
        cyaw = _bin_to_yaw(ib, bins)

        for move_dir, d_bin, turn_pen, rev_pen in primitives:
            nb = (ib + d_bin) % bins
            nyaw = _bin_to_yaw(nb, bins)

            if move_dir == 0:
                if not is_turn_safe(grid, cx, cy, cyaw, nyaw, cfg):
                    continue
                nx, ny = cx, cy
                nix, niy = ix, iy
                ndir = cur_dir
                dist_cost = 0.05
                dir_change_pen = 0.0
                d_label = 'forward'
            else:
                nx = cx + move_dir * step * math.cos(nyaw)
                ny = cy + move_dir * step * math.sin(nyaw)
                mx, my = 0.5 * (cx + nx), 0.5 * (cy + ny)
                if not (
                    is_footprint_safe(grid, mx, my, 0.5 * (cyaw + nyaw) if abs(d_bin) <= 2 else nyaw, cfg)
                    and is_footprint_safe(grid, nx, ny, nyaw, cfg)
                ):
                    continue
                nix, niy = round(nx / step), round(ny / step)
                ndir = move_dir
                dist_cost = step
                dir_change_pen = 0.50 if (cur_dir != ndir) else 0.0
                d_label = 'forward' if move_dir > 0 else 'reverse'

            # Obstacle proximity penalty from navigation_costmap cell value
            cgx, cgy = grid.world_to_grid(nx, ny)
            prox_pen = max(0, grid.get(cgx, cgy)) * 0.025

            nxt = (nix, niy, nb, ndir)
            tentative_g = g_score[cur] + dist_cost + turn_pen + rev_pen + dir_change_pen + prox_pen
            if tentative_g < g_score.get(nxt, float('inf')):
                came_from[nxt] = (cur, d_label)
                g_score[nxt] = tentative_g
                counter += 1
                f_val = tentative_g + 1.15 * math.hypot(gx_goal - nx, gy_goal - ny)
                heapq.heappush(open_heap, (f_val, counter, nxt))

    return None


def astar_plan(
    grid: GridMap,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    cfg: Optional[CostmapConfig] = None,
) -> Optional[List[Tuple[float, float]]]:
    """2D A* compatibility wrapper returning [(x, y), ...]."""
    route = heading_aware_astar(grid, (start_xy[0], start_xy[1], 0.0), (goal_xy[0], goal_xy[1], None), cfg)
    if route is None:
        return None
    return [(w.x, w.y) for w in route]


def astar_plan_two_tier(
    original_grid: GridMap,
    inflated_grid: GridMap,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    cfg: Optional[CostmapConfig] = None,
) -> Tuple[Optional[List[Tuple[float, float]]], bool]:
    """Try inflated costmap first; fall back to uninflated grid in tight complex areas."""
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
    """Verify every segment along path_xy keeps the full asymmetric footprint safe."""
    if not path_xy:
        return False
    for i, (x0, y0) in enumerate(path_xy):
        gx, gy = grid.world_to_grid(x0, y0)
        if not grid.is_free(gx, gy):
            return False
        if i + 1 < len(path_xy):
            x1, y1 = path_xy[i + 1]
            if math.hypot(x1 - x0, y1 - y0) < 1e-4:
                continue
            yaw = math.atan2(y1 - y0, x1 - x0)
            if not is_footprint_safe(grid, x1, y1, yaw, cfg):
                return False
    return True
