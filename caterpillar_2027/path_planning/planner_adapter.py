"""Adapter that connects Phase 3 costmap_astar.py without rewriting it."""

import os
import sys
from typing import Dict, List, Optional, Tuple
import yaml

_PHASE3_PKG_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'caterpillar_phase3')
)
if _PHASE3_PKG_ROOT not in sys.path:
    sys.path.insert(0, _PHASE3_PKG_ROOT)

from caterpillar_phase3.costmap_astar import (  # noqa: E402
    CostmapConfig,
    GridMap,
    Hazard,
    astar_plan_two_tier,
    build_costmaps,
    is_footprint_safe,
    is_path_safe,
    is_turn_safe,
)


class Phase3PlannerAdapter:
    """Wraps the existing Phase 3 planner for the 9 x 5 m 2027 arena & 1.50 x 0.75 m rover."""

    def __init__(self, config: Dict, tuning: Optional[Dict] = None) -> None:
        if tuning is None:
            tuning_path = os.path.join(os.path.dirname(__file__), 'tuning.yaml')
            with open(tuning_path, 'r', encoding='utf-8') as f:
                tuning = yaml.safe_load(f)

        arena = config['arena']
        rover = config['rover']
        self.cfg = CostmapConfig(
            origin_x=float(arena['origin_x']),
            origin_y=float(arena['origin_y']),
            arena_length_m=float(arena['length_m']),
            arena_width_m=float(arena['width_m']),
            resolution_m=float(tuning['resolution_m']),
            robot_length_m=float(rover['length_m']),
            robot_width_m=float(rover['width_m']),
            safety_clearance_m=float(tuning['safety_clearance_m']),
            localization_detection_error_m=float(tuning['localization_detection_error_m']),
            wall_clearance_m=float(tuning['wall_clearance_m']),
            treat_unknown_as_free_test_mode=bool(tuning['treat_unknown_as_free_test_mode']),
        )
        self.hazards = self._parse_hazards(config.get('obstacles', {}))
        self.orig_grid, self.inflated_grid, self.inflation_boxes = build_costmaps(
            self.hazards, self.cfg
        )

    @staticmethod
    def _parse_hazards(obstacles_cfg: Dict) -> List[Hazard]:
        hazards: List[Hazard] = []
        for r in obstacles_cfg.get('rocks', []):
            hazards.append(
                Hazard(
                    hazard_id=str(r['id']),
                    hazard_type='rock',
                    center_x=float(r['x']),
                    center_y=float(r['y']),
                    length=float(r['length']),
                    width=float(r['width']),
                )
            )
        for c in obstacles_cfg.get('craters', []):
            hazards.append(
                Hazard(
                    hazard_id=str(c['id']),
                    hazard_type='hole',
                    center_x=float(c['x']),
                    center_y=float(c['y']),
                    length=float(c['length']),
                    width=float(c['width']),
                )
            )
        return hazards

    def update_hazards(self, hazards: List[Hazard]) -> None:
        """Rebuild original and inflated costmaps for an updated obstacle set."""
        self.hazards = hazards
        self.orig_grid, self.inflated_grid, self.inflation_boxes = build_costmaps(
            self.hazards, self.cfg
        )

    def can_turn_safely(
        self, x: float, y: float, yaw_from: float, yaw_to: float
    ) -> bool:
        """Check whether the 1.50 x 0.75 m rover (1.68 m turning circle) clears walls & hazards."""
        return is_turn_safe(self.orig_grid, x, y, yaw_from, yaw_to, self.cfg)

    def is_pose_safe(self, x: float, y: float, yaw: float) -> bool:
        """Check full 1.50 x 0.75 m oriented footprint against walls and hazards."""
        return is_footprint_safe(self.orig_grid, x, y, yaw, self.cfg)

    def plan(
        self, start_xy: Tuple[float, float], goal_xy: Tuple[float, float]
    ) -> Tuple[Optional[List[Tuple[float, float]]], bool]:
        """Plan path using Phase 3 two-tier A* (inflated first, uninflated fallback)."""
        return astar_plan_two_tier(
            self.orig_grid, self.inflated_grid, start_xy, goal_xy, self.cfg
        )

    def is_route_safe(self, path_xy: List[Tuple[float, float]], used_inflation: bool) -> bool:
        """Verify route against the active grid."""
        grid: GridMap = self.inflated_grid if used_inflation else self.orig_grid
        return is_path_safe(grid, path_xy, self.cfg)
