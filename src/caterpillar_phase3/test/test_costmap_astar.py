"""Tests for CAC 2027 180x100 8-layer costmap, 32-bin heading-aware A*, and arena modes."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from caterpillar_phase3.arena_generator import (
    _in_berm,
    _in_zone,
    generate_random_hazards,
    load_arena_config,
)
from caterpillar_phase3.costmap_astar import (
    CELL_OCCUPIED,
    CELL_UNKNOWN,
    CostmapConfig,
    Hazard,
    build_costmap_layers,
    heading_aware_astar,
    is_footprint_safe,
    is_turn_safe,
)


class TestCAC2027Navigation(unittest.TestCase):
    """End-to-end tests for arena.yaml, 8-layer costmap, 32-bin A*, and blocked goals."""

    def setUp(self) -> None:
        arena_yaml = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'config', 'arena.yaml')
        )
        self.arena_cfg = load_arena_config(arena_yaml)
        ar, rb = self.arena_cfg['arena'], self.arena_cfg['robot']
        uncert = (
            float(rb['localization_uncertainty'])
            + float(rb['detection_uncertainty'])
            + float(rb['tracking_error'])
        )
        self.cfg = CostmapConfig(
            origin_x=float(ar['grid_origin_x']),
            origin_y=float(ar['grid_origin_y']),
            arena_length_m=float(ar['length']),
            arena_width_m=float(ar['width']),
            resolution_m=float(ar['resolution']),
            robot_length_m=float(rb['length']),
            robot_width_m=float(rb['width']),
            front_overhang_m=float(rb['front_overhang']),
            rear_overhang_m=float(rb['rear_overhang']),
            left_extent_m=float(rb['left_extent']),
            right_extent_m=float(rb['right_extent']),
            safety_clearance_m=float(rb['safety_margin']),
            localization_detection_error_m=uncert,
            wall_clearance_m=float(rb['wall_clearance']),
            heading_bins=int(rb['heading_bins']),
            treat_unknown_as_free_test_mode=True,
        )
        self.hazards = [
            Hazard(r['id'], 'rock', float(r['x']), float(r['y']), float(r['diameter']), float(r['diameter']))
            for r in self.arena_cfg['rocks']
        ] + [
            Hazard(c['id'], 'crater', float(c['x']), float(c['y']), float(c['diameter']), float(c['diameter']))
            for c in self.arena_cfg['craters']
        ]

    def test_grid_dimensions_and_separate_layers(self) -> None:
        layers = build_costmap_layers(self.hazards, self.cfg)
        self.assertEqual(layers.arena_map.width_cells, 180)
        self.assertEqual(layers.arena_map.height_cells, 100)
        self.assertEqual(len(layers.navigation_costmap.data), 18000)
        self.assertGreater(layers.rock_layer.data.count(CELL_OCCUPIED), 0)
        self.assertGreater(layers.crater_layer.data.count(CELL_OCCUPIED), 0)
        self.assertEqual(
            layers.obstacle_map.data.count(CELL_OCCUPIED),
            layers.inflated_costmap.data.count(CELL_OCCUPIED),
        )

    def test_start_to_excavation_to_construction_routes(self) -> None:
        layers = build_costmap_layers(self.hazards, self.cfg)
        start = (1.0, -1.0, 0.0)
        exc_stage = (6.80, -1.95, math.pi)
        exc_pose = (7.70, -1.95, math.pi)
        con_pose = (1.00, -3.65, math.pi)

        r1 = heading_aware_astar(layers.navigation_costmap, start, exc_stage, self.cfg)
        self.assertIsNotNone(r1)
        r2 = heading_aware_astar(layers.navigation_costmap, exc_stage, exc_pose, self.cfg)
        self.assertIsNotNone(r2)
        r3 = heading_aware_astar(layers.navigation_costmap, exc_pose, con_pose, self.cfg)
        self.assertIsNotNone(r3)

        for wp in r1 + r2 + r3:
            self.assertTrue(is_footprint_safe(layers.obstacle_map, wp.x, wp.y, wp.yaw, self.cfg))

    def test_blocked_route_and_unreachable_goal(self) -> None:
        # Unreachable goal inside rock R2 (2.65, -0.78)
        layers = build_costmap_layers(self.hazards, self.cfg)
        self.assertIsNone(
            heading_aware_astar(layers.navigation_costmap, (1.0, -1.0, 0.0), (2.65, -0.78, 0.0), self.cfg)
        )

        # Full wall of rocks blocking x = 4.0 across y in [-5.0, 0.0]
        wall_hazards = self.hazards + [
            Hazard(f'block_{i}', 'rock', 4.0, -0.4 * i - 0.2, 0.45, 0.45)
            for i in range(12)
        ]
        blocked_layers = build_costmap_layers(wall_hazards, self.cfg)
        self.assertIsNone(
            heading_aware_astar(blocked_layers.navigation_costmap, (1.0, -1.0, 0.0), (6.80, -1.95, math.pi), self.cfg)
        )

    def test_random_arena_mode_constraints(self) -> None:
        rocks, craters = generate_random_hazards(self.arena_cfg, seed=123, num_rocks=6, num_craters=4)
        self.assertGreaterEqual(len(rocks), 3)
        self.assertGreaterEqual(len(craters), 3)
        for h in rocks + craters:
            r = float(h['diameter']) / 2.0
            self.assertFalse(_in_zone(float(h['x']), float(h['y']), r, self.arena_cfg['starting_zone']))
            self.assertFalse(_in_berm(float(h['x']), float(h['y']), r, self.arena_cfg['berm']))
            self.assertGreaterEqual(float(h['x']) - r, 0.0)
            self.assertLessEqual(float(h['x']) + r, 9.0)
            self.assertGreaterEqual(float(h['y']) - r, -5.0)
            self.assertLessEqual(float(h['y']) + r, 0.0)

    def test_turn_clearance_and_unknown_cells(self) -> None:
        strict_cfg = CostmapConfig(
            origin_x=0.0, origin_y=-5.0, arena_length_m=9.0, arena_width_m=5.0,
            resolution_m=0.05, treat_unknown_as_free_test_mode=False,
        )
        layers = build_costmap_layers(self.hazards, strict_cfg)
        self.assertGreater(layers.obstacle_map.data.count(CELL_UNKNOWN), 0)
        self.assertIsNone(
            heading_aware_astar(layers.navigation_costmap, (1.0, -1.0, 0.0), (6.80, -1.95, math.pi), strict_cfg)
        )
        layers_free = build_costmap_layers([], self.cfg)
        self.assertFalse(is_turn_safe(layers_free.obstacle_map, 1.0, -0.35, 0.0, math.pi / 2.0, self.cfg))


if __name__ == '__main__':
    unittest.main()
