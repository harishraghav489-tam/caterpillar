"""Incremental D* Lite global replanner using the same GridMap and CostmapConfig as A*."""

import heapq
import math
import time
from typing import Dict, List, Optional, Set, Tuple

from .costmap_astar import CELL_OCCUPIED, CELL_UNKNOWN, CostmapConfig, GridMap, Waypoint3D


INF = 1e9


class DStarLitePlanner:
    """Incremental 8-connected D* Lite replanner with diagonal corner-cutting prevention."""

    def __init__(self, grid: GridMap, cfg: CostmapConfig) -> None:
        self.grid = grid
        self.cfg = cfg
        self.g: Dict[Tuple[int, int], float] = {}
        self.rhs: Dict[Tuple[int, int], float] = {}
        self.U: List[Tuple[Tuple[float, float], int, Tuple[int, int]]] = []
        self.in_U: Set[Tuple[int, int]] = set()
        self.km: float = 0.0
        self.start: Tuple[int, int] = (0, 0)
        self.last_start: Tuple[int, int] = (0, 0)
        self.goal: Tuple[int, int] = (0, 0)
        self.counter: int = 0
        self.initialized: bool = False
        self._trav_cache: Dict[Tuple[int, int], bool] = {}
        self.cell_clearance_cells: int = max(
            1, int(math.floor((cfg.robot_width_m / 2.0 + cfg.wall_clearance_m) / grid.resolution))
        )

    def _h(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _key(self, s: Tuple[int, int]) -> Tuple[float, float]:
        val = min(self.g.get(s, INF), self.rhs.get(s, INF))
        return (val + self._h(self.start, s) + self.km, val)

    def _cell_traversable(self, gx: int, gy: int) -> bool:
        cached = self._trav_cache.get((gx, gy))
        if cached is not None:
            return cached
        if not self.grid.in_bounds(gx, gy):
            self._trav_cache[(gx, gy)] = False
            return False
        v = self.grid.get(gx, gy)
        if v >= CELL_OCCUPIED or (v == CELL_UNKNOWN and not self.cfg.treat_unknown_as_free_test_mode):
            self._trav_cache[(gx, gy)] = False
            return False
        # Enforce wall clearance from arena boundaries & obstacle clearance
        wx, wy = self.grid.grid_to_world(gx, gy)
        half_w = self.cfg.robot_width_m / 2.0 + self.cfg.wall_clearance_m
        if not (
            self.cfg.origin_x + half_w <= wx <= self.cfg.origin_x + self.cfg.arena_length_m - half_w
            and self.cfg.origin_y + half_w <= wy <= self.cfg.origin_y + self.cfg.arena_width_m - half_w
        ):
            self._trav_cache[(gx, gy)] = False
            return False
        r_chk = max(1, int(math.ceil(0.45 / self.grid.resolution)))
        for dy in range(-r_chk, r_chk + 1):
            for dx in range(-r_chk, r_chk + 1):
                if dx * dx + dy * dy <= r_chk * r_chk:
                    nv = self.grid.get(gx + dx, gy + dy)
                    if nv >= CELL_OCCUPIED:
                        self._trav_cache[(gx, gy)] = False
                        return False
        self._trav_cache[(gx, gy)] = True
        return True

    def _neighbors(self, s: Tuple[int, int]) -> List[Tuple[int, int]]:
        gx, gy = s
        out: List[Tuple[int, int]] = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx, ny = gx + dx, gy + dy
            if not self._cell_traversable(nx, ny):
                continue
            # Prevent diagonal corner-cutting
            if dx != 0 and dy != 0:
                if not (self._cell_traversable(gx + dx, gy) and self._cell_traversable(gx, gy + dy)):
                    continue
            out.append((nx, ny))
        return out

    def _edge_cost(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        if not (self._cell_traversable(*a) and self._cell_traversable(*b)):
            return INF
        dx, dy = b[0] - a[0], b[1] - a[1]
        if dx != 0 and dy != 0:
            if not (self._cell_traversable(a[0] + dx, a[1]) and self._cell_traversable(a[0], a[1] + dy)):
                return INF
        base = math.hypot(dx, dy)
        occ = max(0, self.grid.get(*b))
        return base + occ * 0.03

    def _update_vertex(self, u: Tuple[int, int]) -> None:
        if u != self.goal:
            nbrs = self._neighbors(u)
            self.rhs[u] = min((self._edge_cost(u, sp) + self.g.get(sp, INF) for sp in nbrs), default=INF)
        self.in_U.discard(u)
        if abs(self.g.get(u, INF) - self.rhs.get(u, INF)) > 1e-6:
            self.counter += 1
            heapq.heappush(self.U, (self._key(u), self.counter, u))
            self.in_U.add(u)

    def _compute_shortest_path(self, max_iters: int = 25000) -> int:
        expanded = 0
        while self.U and expanded < max_iters:
            k_old, _, u = self.U[0]
            k_start = self._key(self.start)
            if not (k_old < k_start or self.rhs.get(self.start, INF) != self.g.get(self.start, INF)):
                break
            heapq.heappop(self.U)
            if u not in self.in_U:
                continue
            self.in_U.discard(u)
            expanded += 1
            k_new = self._key(u)
            if k_old < k_new:
                self.counter += 1
                heapq.heappush(self.U, (k_new, self.counter, u))
                self.in_U.add(u)
            elif self.g.get(u, INF) > self.rhs.get(u, INF):
                self.g[u] = self.rhs[u]
                for s in self._neighbors(u):
                    self._update_vertex(s)
            else:
                self.g[u] = INF
                self._update_vertex(u)
                for s in self._neighbors(u):
                    self._update_vertex(s)
        return expanded

    def initialize(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
    ) -> Tuple[Optional[List[Waypoint3D]], float, int]:
        t0 = time.monotonic()
        self.g.clear()
        self.rhs.clear()
        self.U.clear()
        self.in_U.clear()
        self._trav_cache.clear()
        self.km = 0.0
        self.start = self.grid.world_to_grid(*start_xy)
        self.last_start = self.start
        self.goal = self.grid.world_to_grid(*goal_xy)
        self.rhs[self.goal] = 0.0
        self.counter += 1
        heapq.heappush(self.U, (self._key(self.goal), self.counter, self.goal))
        self.in_U.add(self.goal)
        expanded = self._compute_shortest_path()
        self.initialized = True
        path = self.extract_path(start_xy)
        return path, (time.monotonic() - t0) * 1000.0, expanded

    def update_and_replan(
        self,
        current_xy: Tuple[float, float],
        changed_cells: List[Tuple[int, int]],
    ) -> Tuple[Optional[List[Waypoint3D]], float, int]:
        """Incrementally update affected cells and return (path, replan_ms, expanded_count)."""
        t0 = time.monotonic()
        if not self.initialized:
            gx, gy = self.grid.grid_to_world(*self.goal)
            return self.initialize(current_xy, (gx, gy))

        new_start = self.grid.world_to_grid(*current_xy)
        self.km += self._h(self.last_start, new_start)
        self.last_start = new_start
        self.start = new_start

        affected: Set[Tuple[int, int]] = set()
        r_chk = max(1, int(math.ceil(0.45 / self.grid.resolution)))
        for cx, cy in changed_cells:
            for dx in range(-r_chk, r_chk + 1):
                for dy in range(-r_chk, r_chk + 1):
                    self._trav_cache.pop((cx + dx, cy + dy), None)
            affected.add((cx, cy))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if self.grid.in_bounds(cx + dx, cy + dy):
                        affected.add((cx + dx, cy + dy))
        for cell in affected:
            self._update_vertex(cell)

        expanded = self._compute_shortest_path()
        path = self.extract_path(current_xy)
        return path, (time.monotonic() - t0) * 1000.0, expanded

    def extract_path(self, start_xy: Tuple[float, float]) -> Optional[List[Waypoint3D]]:
        if self.g.get(self.start, INF) >= INF:
            return None
        cur = self.start
        cells: List[Tuple[int, int]] = [cur]
        visited: Set[Tuple[int, int]] = {cur}
        for _ in range(self.grid.width_cells * self.grid.height_cells):
            if cur == self.goal:
                break
            nbrs = self._neighbors(cur)
            if not nbrs:
                return None
            nxt = min(nbrs, key=lambda sp: self._edge_cost(cur, sp) + self.g.get(sp, INF))
            if self._edge_cost(cur, nxt) + self.g.get(nxt, INF) >= INF or nxt in visited:
                return None
            cells.append(nxt)
            visited.add(nxt)
            cur = nxt
        if cur != self.goal:
            return None

        wps: List[Waypoint3D] = []
        for i, (gx, gy) in enumerate(cells):
            wx, wy = start_xy if i == 0 else self.grid.grid_to_world(gx, gy)
            if i + 1 < len(cells):
                nx, ny = self.grid.grid_to_world(*cells[i + 1])
                yaw = math.atan2(ny - wy, nx - wx)
            else:
                yaw = wps[-1].yaw if wps else 0.0
            wps.append(Waypoint3D(wx, wy, yaw, 'forward'))
        return wps
