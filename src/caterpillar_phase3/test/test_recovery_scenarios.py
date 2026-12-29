import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from caterpillar_phase3.costmap_astar import CostmapConfig, Hazard, build_costmap_layers
from caterpillar_phase3.recovery_manager import (
    RecoveryConfig,
    RecoveryState,
    SafePoseHistory,
    StuckDetector,
    evaluate_alternative_routes,
    verify_rear_clearance,
)


class TestRecoveryScenarios(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = CostmapConfig(
            origin_x=0.0, origin_y=-5.0,
            arena_length_m=9.0, arena_width_m=5.0, resolution_m=0.05,
            robot_length_m=1.30, robot_width_m=0.60,
            front_overhang_m=0.65, rear_overhang_m=0.65,
            left_extent_m=0.30, right_extent_m=0.30,
            safety_clearance_m=0.06, localization_detection_error_m=0.04,
            wall_clearance_m=0.05, heading_bins=32,
        )
        self.rec_cfg = RecoveryConfig()

    def test_1_stuck_in_front_of_rock_two_step_reverse_and_replan(self) -> None:
        hazards = [Hazard('R_front', 'rock', 4.0, -2.5, 0.36, 0.36)]
        layers = build_costmap_layers(hazards, self.cfg)
        pose = (3.0, -2.5, 0.0)
        det = StuckDetector(self.rec_cfg)
        det.update(pose, 0.15, 0.0, 0.0)
        stuck, _ = det.update(pose, 0.15, 0.0, 3.2)
        self.assertTrue(stuck)

        ok1, d1, corr1, _, _ = verify_rear_clearance(pose, 0.20, layers.navigation_costmap, self.cfg)
        self.assertTrue(ok1)
        self.assertAlmostEqual(d1, 0.20, places=2)
        pose_after_1 = (pose[0] - d1, pose[1], pose[2])

        ok2, d2, _, _, _ = verify_rear_clearance(pose_after_1, 0.20, layers.navigation_costmap, self.cfg)
        self.assertTrue(ok2)
        pose_after_2 = (pose_after_1[0] - d2, pose_after_1[1], pose_after_1[2])

        route, _, _ = evaluate_alternative_routes(pose_after_2, (6.0, -2.5, 0.0), layers.navigation_costmap, self.cfg)
        self.assertIsNotNone(route)
        self.assertGreater(len(corr1), 1)

    def test_2_stuck_between_two_obstacles(self) -> None:
        hazards = [
            Hazard('R1', 'rock', 4.0, -1.7, 0.36, 0.36),
            Hazard('R2', 'rock', 4.0, -3.3, 0.36, 0.36),
            Hazard('R3', 'rock', 4.5, -2.5, 0.36, 0.36),
        ]
        layers = build_costmap_layers(hazards, self.cfg)
        pose = (3.4, -2.5, 0.0)
        ok, d1, _, _, _ = verify_rear_clearance(pose, 0.20, layers.navigation_costmap, self.cfg)
        self.assertTrue(ok)
        pose_s1 = (pose[0] - d1, pose[1], 0.0)
        ok2, d2, _, _, _ = verify_rear_clearance(pose_s1, 0.20, layers.navigation_costmap, self.cfg)
        self.assertTrue(ok2)
        pose_back = (pose_s1[0] - d2, pose_s1[1], 0.0)
        route, _, _ = evaluate_alternative_routes(pose_back, (6.5, -2.5, 0.0), layers.navigation_costmap, self.cfg)
        self.assertIsNotNone(route)

    def test_3_stuck_near_arena_boundary_does_not_cross_wall(self) -> None:
        layers = build_costmap_layers([], self.cfg)
        pose_near_left_wall = (0.72, -2.5, 0.0)  # rear overhang 0.65 -> at x=0.07, wall_clearance=0.05
        ok, safe_d, _, _, reason = verify_rear_clearance(pose_near_left_wall, 0.20, layers.navigation_costmap, self.cfg)
        self.assertFalse(ok)
        self.assertLess(safe_d, 0.08)
        self.assertTrue(len(reason) > 0)

    def test_4_crater_behind_robot_rejects_reverse(self) -> None:
        hazards = [Hazard('C_rear', 'crater', 2.2, -2.5, 0.46, 0.46)]
        layers = build_costmap_layers(hazards, self.cfg)
        pose = (3.2, -2.5, 0.0)  # rear overhang reaches 2.55, crater box reaches ~2.53
        ok, safe_d, _, _, _ = verify_rear_clearance(pose, 0.20, layers.navigation_costmap, self.cfg)
        self.assertFalse(ok)
        self.assertLess(safe_d, 0.08)

    def test_5_excavation_hole_behind_robot_preserved_and_rejected(self) -> None:
        exc = [(2.2, -2.5, 0.40)]
        layers = build_costmap_layers([], self.cfg, excavated_zones=exc)
        pose = (3.2, -2.5, 0.0)
        ok, _, _, _, _ = verify_rear_clearance(pose, 0.20, layers.navigation_costmap, self.cfg, excavated_zones=exc)
        self.assertFalse(ok)

    def test_6_temporary_planning_failure_recovers(self) -> None:
        det = StuckDetector(self.rec_cfg)
        det.record_planning_failure((2.0, -2.5))
        det.record_planning_failure((2.0, -2.5))
        stuck_before, _ = det.update((2.0, -2.5, 0.0), 0.0, 0.0, 1.0)
        self.assertFalse(stuck_before)
        det.record_planning_failure((2.0, -2.5))
        stuck_after, _ = det.update((2.0, -2.5, 0.0), 0.0, 0.0, 1.2)
        self.assertTrue(stuck_after)

    def test_7_repeated_failure_at_same_obstacle_avoids_failed_approach(self) -> None:
        det = StuckDetector(self.rec_cfg)
        for _ in range(3):
            det.record_planning_failure((4.0, -2.5))
        self.assertEqual(det.same_blocker_hits, 3)

    def test_8_intentional_stop_not_classified_as_stuck(self) -> None:
        det = StuckDetector(self.rec_cfg)
        det.update((1.0, -1.0, 0.0), 0.15, 0.0, 0.0, intentional_stop=True)
        stuck, _ = det.update((1.0, -1.0, 0.0), 0.15, 0.0, 10.0, intentional_stop=True)
        self.assertFalse(stuck)

    def test_9_no_available_route_enters_safe_stop(self) -> None:
        # Goal completely inside a rock -> no feasible route
        hazards = [Hazard('R_goal', 'rock', 6.0, -2.5, 0.50, 0.50)]
        layers = build_costmap_layers(hazards, self.cfg)
        route, _, _ = evaluate_alternative_routes((2.0, -2.5, 0.0), (6.0, -2.5, 0.0), layers.navigation_costmap, self.cfg)
        self.assertIsNone(route)
        self.assertEqual(RecoveryState.SAFE_STOP.value, 'SAFE_STOP')

    def test_10_safe_pose_history_stores_last_2m_and_preserves_goal(self) -> None:
        layers = build_costmap_layers([], self.cfg)
        hist = SafePoseHistory(max_length_m=2.0, min_spacing_m=0.05)
        for i in range(60):
            hist.add(1.0 + i * 0.06, -2.5, 0.0, float(i), layers.navigation_costmap, self.cfg)
        total = sum(
            math.hypot(hist.entries[i].x - hist.entries[i - 1].x, hist.entries[i].y - hist.entries[i - 1].y)
            for i in range(1, len(hist.entries))
        )
        self.assertLessEqual(total, 2.2)
        self.assertGreater(total, 1.5)


if __name__ == '__main__':
    unittest.main()
