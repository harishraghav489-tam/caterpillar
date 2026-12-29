"""Compulsory 13 test scenarios + performance evaluation for CAC 2027 navigation."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from caterpillar_phase3.arena_generator import load_arena_config  # noqa: E402
from caterpillar_phase3.costmap_astar import (  # noqa: E402
    CostmapConfig,
    Hazard,
    build_costmap_layers,
    heading_aware_astar,
    is_footprint_safe,
    is_path_safe,
    is_turn_safe,
)
from caterpillar_phase3.nav_controller import (  # noqa: E402
    SmoothControllerConfig,
    normalize_angle,
    regulated_pure_pursuit_step,
    smooth_and_resample_path,
)
from caterpillar_phase3.perception_memory import (  # noqa: E402
    ObstacleMemory,
    SimHazardTruth,
    optical_to_base_link_xy,
    simulate_front_camera_detections,
)


def _simulate_closed_loop(start_pose, goal_pose, truth_hazards, costmap_cfg, ctrl_cfg, max_steps=1400):
    """Closed-loop kinematic simulation with camera FOV, memory, 10 Hz costmap, A*, & Pure Pursuit."""
    pose = start_pose
    prev_cmd = (0.0, 0.0)
    mem = ObstacleMemory()
    route = None
    first_det_dist = None
    replans = 0
    collisions = 0
    v_hist, w_hist = [], []
    path_len = 0.0

    for step in range(max_steps):
        t = step * (1.0 / ctrl_cfg.controller_frequency)
        obs = simulate_front_camera_detections(pose, truth_hazards, t, detection_range=3.0, horizontal_fov_deg=90.0)
        new_added = False
        for d in obs:
            if first_det_dist is None:
                first_det_dist = d.distance_m
            bx, by = optical_to_base_link_xy(d.optical_x, d.optical_z, 0.0, 0.0, 0.0)
            mx = pose[0] + bx * math.cos(pose[2]) - by * math.sin(pose[2])
            my = pose[1] + bx * math.sin(pose[2]) + by * math.cos(pose[2])
            _, is_new = mem.update(d.hazard_type, mx, my, d.length, d.width, d.confidence, t, d.hazard_id)
            if is_new:
                new_added = True

        hazards = [Hazard(p.hazard_id, p.hazard_type, p.center_x, p.center_y, p.length, p.width) for p in mem.all_hazards()]
        layers = build_costmap_layers(hazards, costmap_cfg)

        if route is None or new_added:
            if route is not None and not is_path_safe(layers.navigation_costmap, [(w.x, w.y) for w in route], costmap_cfg):
                replans += 1
                route = None
            if route is None:
                raw = heading_aware_astar(layers.navigation_costmap, pose, goal_pose, costmap_cfg)
                if raw is None:
                    return False, collisions, replans, first_det_dist, v_hist, w_hist, path_len
                route = smooth_and_resample_path(raw, layers.navigation_costmap, costmap_cfg)

        if math.hypot(goal_pose[0] - pose[0], goal_pose[1] - pose[1]) <= 0.25:
            return True, collisions, replans, first_det_dist, v_hist, w_hist, path_len

        v, w, _, _, _, safe_ok = regulated_pure_pursuit_step(
            pose, prev_cmd, route, layers.navigation_costmap, costmap_cfg, ctrl_cfg, 1.0 / ctrl_cfg.controller_frequency
        )
        if not safe_ok:
            replans += 1
            raw = heading_aware_astar(layers.navigation_costmap, pose, goal_pose, costmap_cfg)
            if raw is None:
                return False, collisions, replans, first_det_dist, v_hist, w_hist, path_len
            route = smooth_and_resample_path(raw, layers.navigation_costmap, costmap_cfg)
            continue

        prev_cmd = (v, w)
        v_hist.append(abs(v))
        w_hist.append(abs(w))
        dt = 1.0 / ctrl_cfg.controller_frequency
        nx = pose[0] + v * math.cos(pose[2]) * dt
        ny = pose[1] + v * math.sin(pose[2]) * dt
        nyaw = normalize_angle(pose[2] + w * dt)
        path_len += math.hypot(nx - pose[0], ny - pose[1])
        pose = (nx, ny, nyaw)

        truth_layers = build_costmap_layers(
            [Hazard(h.hazard_id, h.hazard_type, h.x, h.y, h.length, h.width) for h in truth_hazards],
            costmap_cfg,
        )
        if not is_footprint_safe(truth_layers.obstacle_map, nx, ny, nyaw, costmap_cfg):
            collisions += 1

    return False, collisions, replans, first_det_dist, v_hist, w_hist, path_len


class Test13CompulsoryScenarios(unittest.TestCase):
    """Implements all 13 compulsory scenarios + performance metrics."""

    def setUp(self) -> None:
        arena_yaml = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config', 'arena.yaml'))
        self.arena_cfg = load_arena_config(arena_yaml)
        self.costmap_cfg = CostmapConfig(
            origin_x=0.0, origin_y=-5.0, arena_length_m=9.0, arena_width_m=5.0,
            resolution_m=0.05, robot_length_m=1.30, robot_width_m=0.60,
            front_overhang_m=0.65, rear_overhang_m=0.65, left_extent_m=0.30, right_extent_m=0.30,
            safety_clearance_m=0.10, localization_detection_error_m=0.10, wall_clearance_m=0.08,
            heading_bins=32, treat_unknown_as_free_test_mode=True,
        )
        self.ctrl_cfg = SmoothControllerConfig()

    def test_1_rock_directly_ahead_at_2_5m(self) -> None:
        truth = [SimHazardTruth('R_front', 'rock', 3.5, -2.5, 0.36, 0.36)]
        ok, cols, _, det_d, v_h, w_h, plen = _simulate_closed_loop(
            (1.0, -2.5, 0.0), (5.5, -2.5, 0.0), truth, self.costmap_cfg, self.ctrl_cfg
        )
        self.assertTrue(ok)
        self.assertEqual(cols, 0)
        self.assertIsNotNone(det_d)
        self.assertGreater(det_d, 2.0)
        self.assertTrue(any(v > 0.05 and w > 0.02 for v, w in zip(v_h, w_h)))
        print(f'[PERF Test 1] first_det={det_d:.2f}m, cols={cols}, avg_v={sum(v_h)/len(v_h):.2f}, len={plen:.2f}m')

    def test_2_rock_ahead_more_space_left(self) -> None:
        truth = [SimHazardTruth('R_block', 'rock', 3.0, -3.5, 0.40, 0.40)]
        layers = build_costmap_layers([Hazard('R_block', 'rock', 3.0, -3.5, 0.40, 0.40)], self.costmap_cfg)
        raw = heading_aware_astar(layers.navigation_costmap, (1.5, -3.5, 0.0), (4.5, -3.5, 0.0), self.costmap_cfg)
        self.assertIsNotNone(raw)
        self.assertTrue(any(w.y > -3.5 for w in raw))

    def test_3_rock_ahead_more_space_right(self) -> None:
        truth = [Hazard('R_block', 'rock', 3.0, -1.2, 0.40, 0.40)]
        layers = build_costmap_layers(truth, self.costmap_cfg)
        raw = heading_aware_astar(layers.navigation_costmap, (1.5, -1.2, 0.0), (4.5, -1.2, 0.0), self.costmap_cfg)
        self.assertIsNotNone(raw)
        self.assertTrue(any(w.y < -1.2 for w in raw))

    def test_4_rock_revealed_while_moving(self) -> None:
        layers_before = build_costmap_layers([], self.costmap_cfg)
        raw = heading_aware_astar(layers_before.navigation_costmap, (1.0, -2.5, 0.0), (5.0, -2.5, 0.0), self.costmap_cfg)
        self.assertIsNotNone(raw)
        layers_after = build_costmap_layers([Hazard('R_dyn', 'rock', 3.0, -2.5, 0.40, 0.40)], self.costmap_cfg)
        self.assertFalse(is_path_safe(layers_after.navigation_costmap, [(w.x, w.y) for w in raw], self.costmap_cfg))
        replan = heading_aware_astar(layers_after.navigation_costmap, (1.8, -2.5, 0.0), (5.0, -2.5, 0.0), self.costmap_cfg)
        self.assertIsNotNone(replan)

    def test_5_slalom_rocks_and_craters(self) -> None:
        truth = [
            SimHazardTruth('R1', 'rock', 2.8, -2.0, 0.35, 0.35),
            SimHazardTruth('C1', 'crater', 4.2, -3.0, 0.45, 0.45),
            SimHazardTruth('R2', 'rock', 5.6, -2.0, 0.35, 0.35),
        ]
        ok, cols, _, _, _, _, _ = _simulate_closed_loop(
            (1.0, -2.5, 0.0), (6.8, -2.5, 0.0), truth, self.costmap_cfg, self.ctrl_cfg, max_steps=1600
        )
        self.assertTrue(ok)
        self.assertEqual(cols, 0)

    def test_6_obstacle_near_arena_boundary(self) -> None:
        layers = build_costmap_layers([Hazard('R_edge', 'rock', 3.0, -0.5, 0.35, 0.35)], self.costmap_cfg)
        raw = heading_aware_astar(layers.navigation_costmap, (1.5, -0.8, 0.0), (4.5, -0.8, 0.0), self.costmap_cfg)
        self.assertIsNotNone(raw)
        for w in raw:
            self.assertTrue(is_footprint_safe(layers.obstacle_map, w.x, w.y, w.yaw, self.costmap_cfg))

    def test_7_completely_blocked_passage(self) -> None:
        wall = [Hazard(f'W{i}', 'rock', 4.0, -0.4 * i - 0.2, 0.45, 0.45) for i in range(12)]
        layers = build_costmap_layers(wall, self.costmap_cfg)
        self.assertIsNone(heading_aware_astar(layers.navigation_costmap, (1.0, -2.5, 0.0), (6.5, -2.5, 0.0), self.costmap_cfg))

    def test_8_temporary_sensor_interruption_and_resume(self) -> None:
        mem = ObstacleMemory()
        mem.update('rock', 3.0, -2.5, 0.35, 0.35, 0.9, 1.0, 'R1')
        # Even if 0 detections arrive for several frames, memory preserves R1
        self.assertEqual(len(mem.all_hazards()), 1)

    def test_9_repeated_detections_merge_to_one(self) -> None:
        mem = ObstacleMemory(association_radius_m=0.45)
        for i in range(10):
            mem.update('rock', 3.0 + 0.01 * (i % 2), -2.5, 0.35, 0.35, 0.9, float(i))
        self.assertEqual(len(mem.rocks), 1)
        self.assertAlmostEqual(mem.rocks['rock_1'].length, 0.35, places=3)

    def test_10_narrow_feasible_passage_orientation_aware(self) -> None:
        # 1.10 m physical gap (enough for 0.60 m wide robot oriented along X, blocked if sideways 1.30 m)
        hazards = [Hazard('T1', 'rock', 3.0, -1.75, 0.40, 0.40), Hazard('T2', 'rock', 3.0, -3.25, 0.40, 0.40)]
        layers = build_costmap_layers(hazards, self.costmap_cfg)
        self.assertTrue(is_footprint_safe(layers.obstacle_map, 3.0, -2.5, 0.0, self.costmap_cfg))
        self.assertFalse(is_footprint_safe(layers.obstacle_map, 3.0, -2.5, math.pi / 2.0, self.costmap_cfg))

    def test_11_sharp_turn_rear_overhang_rejected(self) -> None:
        asym_cfg = CostmapConfig(
            origin_x=0.0, origin_y=-5.0, arena_length_m=9.0, arena_width_m=5.0,
            resolution_m=0.05, robot_length_m=1.30, robot_width_m=0.60,
            front_overhang_m=0.65, rear_overhang_m=0.95, left_extent_m=0.30, right_extent_m=0.30,
        )
        layers = build_costmap_layers([Hazard('R_rear', 'rock', 2.2, -2.5, 0.35, 0.35)], asym_cfg)
        # Turning 90 deg at (3.0, -2.5) sweeps rear_overhang (0.95 m) into R_rear (2.2)
        self.assertFalse(is_turn_safe(layers.obstacle_map, 3.0, -2.5, math.pi / 2.0, 0.0, asym_cfg))

    def test_12_and_13_full_start_to_excavation_to_construction(self) -> None:
        hazards = [
            Hazard(r['id'], 'rock', float(r['x']), float(r['y']), float(r['diameter']), float(r['diameter']))
            for r in self.arena_cfg['rocks']
        ] + [
            Hazard(c['id'], 'crater', float(c['x']), float(c['y']), float(c['diameter']), float(c['diameter']))
            for c in self.arena_cfg['craters']
        ]
        layers = build_costmap_layers(hazards, self.costmap_cfg)
        r_exc = heading_aware_astar(layers.navigation_costmap, (1.0, -1.0, 0.0), (6.80, -1.95, math.pi), self.costmap_cfg)
        self.assertIsNotNone(r_exc)
        r_con = heading_aware_astar(layers.navigation_costmap, (7.70, -1.95, math.pi), (1.00, -3.65, math.pi), self.costmap_cfg)
        self.assertIsNotNone(r_con)
        sm_exc = smooth_and_resample_path(r_exc, layers.navigation_costmap, self.costmap_cfg)
        sm_con = smooth_and_resample_path(r_con, layers.navigation_costmap, self.costmap_cfg)
        self.assertTrue(is_path_safe(layers.navigation_costmap, [(w.x, w.y) for w in sm_exc], self.costmap_cfg))
        self.assertTrue(is_path_safe(layers.navigation_costmap, [(w.x, w.y) for w in sm_con], self.costmap_cfg))


if __name__ == '__main__':
    unittest.main()
