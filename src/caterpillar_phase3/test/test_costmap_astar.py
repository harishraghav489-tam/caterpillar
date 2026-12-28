"""Unit tests for Phase 3 costmap, rectangular inflation, and A* planner."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from caterpillar_phase3.costmap_astar import (
    CELL_FREE,
    CELL_INFLATED,
    CELL_OCCUPIED,
    CELL_UNKNOWN,
    CostmapConfig,
    GridMap,
    Hazard,
    astar_plan,
    astar_plan_two_tier,
    build_costmaps,
    compute_robot_turning_radius,
    is_footprint_safe,
    is_path_safe,
    is_turn_safe,
)


class TestCostmapAndAStar(unittest.TestCase):
    """Tests for rectangular inflation, boundary safety, corner-cutting, and replanning."""

    def setUp(self) -> None:
        self.cfg = CostmapConfig()
        self.initial_hazards = [
            Hazard('rock_1', 'rock', 1.6, 1.4, 0.35, 0.35),
            Hazard('rock_2', 'rock', 2.8, -1.5, 0.35, 0.35),
            Hazard('rock_3', 'rock', 3.7, -0.3, 0.35, 0.35),
            Hazard('hole_1', 'hole', 1.6, -1.5, 0.60, 0.60),
            Hazard('hole_2', 'hole', 2.8, 1.5, 0.60, 0.60),
            Hazard('hole_3', 'hole', 6.8, -1.8, 0.60, 0.60),
        ]

    def test_turning_radius_not_half_width(self) -> None:
        radius = compute_robot_turning_radius(1.20, 0.50)
        self.assertAlmostEqual(radius, math.hypot(0.60, 0.25), places=6)
        self.assertGreater(radius, 0.50)

    def test_original_separate_from_inflated(self) -> None:
        orig, inf, boxes = build_costmaps(self.initial_hazards, self.cfg)
        self.assertEqual(len(boxes), 6)
        self.assertEqual(orig.data.count(CELL_INFLATED), 0)
        self.assertGreater(inf.data.count(CELL_INFLATED), 0)
        self.assertEqual(orig.data.count(CELL_OCCUPIED), inf.data.count(CELL_OCCUPIED))

    def test_path_avoids_rocks_and_holes_and_stays_in_arena(self) -> None:
        _, inf, _ = build_costmaps(self.initial_hazards, self.cfg)
        path_exc = astar_plan(inf, (0.0, 0.0), (4.5, 1.3))
        self.assertIsNotNone(path_exc)
        self.assertTrue(is_path_safe(inf, path_exc))

        path_con = astar_plan(inf, (4.5, 1.3), (4.5, -1.3))
        self.assertIsNotNone(path_con)
        self.assertTrue(is_path_safe(inf, path_con))

        # Verify full 1.20 m x 0.50 m oriented footprint stays inside the 9 x 5 m acrylic walls
        for i in range(len(path_exc) - 1):
            x0, y0 = path_exc[i]
            x1, y1 = path_exc[i + 1]
            yaw = math.atan2(y1 - y0, x1 - x0)
            self.assertTrue(is_footprint_safe(inf, x1, y1, yaw, self.cfg))

        for i in range(len(path_con) - 1):
            x0, y0 = path_con[i]
            x1, y1 = path_con[i + 1]
            yaw = math.atan2(y1 - y0, x1 - x0)
            self.assertTrue(is_footprint_safe(inf, x1, y1, yaw, self.cfg))

    def test_acrylic_wall_blocks_robot_near_boundary(self) -> None:
        _, inf, _ = build_costmaps([], self.cfg)
        # Robot nose/tail pointing into y_max=2.5 wall at y=2.1 must be rejected
        self.assertFalse(is_footprint_safe(inf, 2.0, 2.1, math.pi / 2.0, self.cfg))

    def test_blocked_goal_returns_none(self) -> None:
        _, inf, _ = build_costmaps(self.initial_hazards, self.cfg)
        # Goal right on top of rock_1
        self.assertIsNone(astar_plan(inf, (0.0, 0.0), (1.6, 1.4)))

    def test_new_hazard_triggers_unsafe_and_replan(self) -> None:
        _, inf_before, _ = build_costmaps(self.initial_hazards, self.cfg)
        initial_path = astar_plan(inf_before, (0.0, 0.0), (4.5, 1.3))
        self.assertIsNotNone(initial_path)

        # Drop rock_demo_4 right on a waypoint along the initial path
        mid_x, mid_y = initial_path[int(len(initial_path) * 0.70)]
        updated_hazards = self.initial_hazards + [
            Hazard('rock_demo_4', 'rock', mid_x, mid_y, 0.35, 0.35)
        ]
        _, inf_after, _ = build_costmaps(updated_hazards, self.cfg)
        orig, _, _ = build_costmaps(updated_hazards, self.cfg)

        self.assertFalse(is_path_safe(inf_after, initial_path))
        replanned, _ = astar_plan_two_tier(orig, inf_after, (0.0, 0.0), (4.5, 1.3), self.cfg)
        self.assertIsNotNone(replanned)
        self.assertTrue(is_path_safe(orig, replanned, self.cfg))

        # Also verify construction goal (4.5, -1.3) remains reachable after rock_demo_4
        path_con = astar_plan(inf_after, (4.5, 1.3), (4.5, -1.3))
        self.assertIsNotNone(path_con)
        self.assertTrue(is_path_safe(inf_after, path_con))

    def test_diagonal_does_not_cut_corners(self) -> None:
        # 3x3 grid with (1, 0) and (0, 1) blocked: diagonal (0,0) -> (1,1) must fail
        grid = GridMap(
            width_cells=3,
            height_cells=3,
            resolution=1.0,
            origin_x=0.0,
            origin_y=0.0,
            data=[
                CELL_FREE, CELL_OCCUPIED, CELL_FREE,
                CELL_OCCUPIED, CELL_FREE, CELL_FREE,
                CELL_FREE, CELL_FREE, CELL_FREE,
            ],
        )
        self.assertIsNone(astar_plan(grid, (0.5, 0.5), (1.5, 1.5)))

    def test_unknown_cells_blocked_when_test_mode_disabled(self) -> None:
        cfg_strict = CostmapConfig(treat_unknown_as_free_test_mode=False)
        orig, inf, _ = build_costmaps(self.initial_hazards, cfg_strict)
        self.assertGreater(orig.data.count(CELL_UNKNOWN), 0)
        self.assertIsNone(astar_plan(inf, (0.0, 0.0), (4.5, 1.1)))

    def test_two_tier_uses_uninflated_in_complex_tight_corridor(self) -> None:
        # Tight barrier across x=2.0 with only a 0.80 m gap at y in [-0.40, +0.40]:
        # 0.20 m inflation shrinks gap to 0.40 m (< 0.50 m robot width), so inflated fails
        # while uninflated fallback safely passes the 0.50 m robot through.
        tight_hazards = [
            Hazard('r_top', 'rock', 2.0, 1.45, 0.40, 2.10),
            Hazard('r_bot', 'rock', 2.0, -1.45, 0.40, 2.10),
        ]
        orig, inf, _ = build_costmaps(tight_hazards, self.cfg)
        self.assertIsNone(astar_plan(inf, (0.0, 0.0), (4.0, 0.0), self.cfg))
        path, used_inf = astar_plan_two_tier(orig, inf, (0.0, 0.0), (4.0, 0.0), self.cfg)
        self.assertIsNotNone(path)
        self.assertFalse(used_inf)
        self.assertTrue(is_path_safe(orig, path, self.cfg))

    def test_turn_sweep_prevents_hitting_wall(self) -> None:
        _, inf, _ = build_costmaps([], self.cfg)
        # Parallel to top wall at y=1.84 is safe, but turning 90 deg into y=2.5 wall is unsafe
        self.assertTrue(is_footprint_safe(inf, 2.0, 1.84, 0.0, self.cfg))
        self.assertFalse(is_turn_safe(inf, 2.0, 1.84, 0.0, math.pi / 2.0, self.cfg))


if __name__ == '__main__':
    unittest.main()
