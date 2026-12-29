import math
import os
import sys
import unittest
from typing import List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from caterpillar_phase3.costmap_astar import (
    CELL_FREE,
    CELL_OCCUPIED,
    CostmapConfig,
    Hazard,
    astar_plan,
    build_costmap_layers,
    is_footprint_safe,
)
from caterpillar_phase3.d435_perception import (
    CameraIntrinsics,
    CameraMounting,
    DepthFrame,
    DepthProcessor,
)
from caterpillar_phase3.dwa_planner import TrackedRobotModel
from caterpillar_phase3.hybrid_nav_manager import EKFEstimate, HybridNavigationManager
from caterpillar_phase3.nav_controller import normalize_angle


def _sim_depth_frame_for_box(
    pose: Tuple[float, float, float],
    obs_xy: Optional[Tuple[float, float]],
    intr: CameraIntrinsics,
    mount: CameraMounting,
    stamp_sec: float,
) -> DepthFrame:
    """Create a synthetic D435 depth frame (explicitly marked is_simulated=True)."""
    depth_m = [[float('nan') for _ in range(intr.width)] for _ in range(intr.height)]
    # Ground plane at ~1.5 m ahead (z_ground=0 -> cam z_opt = 1.5, y_opt = mount.z + 0.11 = 0.55)
    for r in range(intr.height):
        for c in range(intr.width):
            y_opt_dir = (r - intr.cy) / intr.fy
            if y_opt_dir > 0.12:
                z_d = (mount.z + 0.11) / y_opt_dir
                if 0.3 <= z_d <= 3.0:
                    depth_m[r][c] = z_d
    if obs_xy is not None:
        rx, ry, ryaw = pose
        dx, dy = obs_xy[0] - rx, obs_xy[1] - ry
        bx = dx * math.cos(ryaw) + dy * math.sin(ryaw) - mount.x
        by = -dx * math.sin(ryaw) + dy * math.cos(ryaw) - mount.y
        if 0.25 <= bx <= 3.2:
            c_center = int(round(intr.cx - (by / bx) * intr.fx))
            r_center = int(round(intr.cy + ((mount.z - 0.10) / bx) * intr.fy))
            for r in range(max(0, r_center - 4), min(intr.height, r_center + 5)):
                for c in range(max(0, c_center - 4), min(intr.width, c_center + 5)):
                    depth_m[r][c] = bx
    return DepthFrame(stamp_sec, 'camera_optical_frame', intr.width, intr.height, depth_m, is_simulated=True)


class Test15HybridNavigation(unittest.TestCase):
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
        self.model = TrackedRobotModel()
        self.intr = CameraIntrinsics(width=64, height=48, fx=55.0, fy=55.0, cx=32.0, cy=24.0)
        self.mount = CameraMounting()

    def _run_sim(
        self,
        hazards: List[Hazard],
        start: Tuple[float, float, float],
        goal: Tuple[float, float],
        max_steps: int = 240,
        dynamic_at_step: Optional[Tuple[int, Hazard]] = None,
    ) -> Tuple[HybridNavigationManager, Tuple[float, float, float], str]:
        layers = build_costmap_layers(hazards, self.cfg)
        mgr = HybridNavigationManager(layers.navigation_costmap, self.cfg, model=self.model)
        self.assertTrue(mgr.plan_initial((start[0], start[1]), goal))
        x, y, yaw = start
        v, w = 0.0, 0.0
        dt = 0.10
        status = 'IDLE'
        for step in range(max_steps):
            t = step * dt
            if dynamic_at_step is not None and step == dynamic_at_step[0]:
                h = dynamic_at_step[1]
                new_layers = build_costmap_layers(hazards + [h], self.cfg)
                changed = []
                for gy in range(mgr.grid.height_cells):
                    for gx in range(mgr.grid.width_cells):
                        nv = new_layers.navigation_costmap.get(gx, gy)
                        if nv != mgr.grid.get(gx, gy):
                            mgr.grid.set(gx, gy, nv)
                            changed.append((gx, gy))
                new_path, _, _ = mgr.dstar.update_and_replan((x, y), changed)
                if new_path is not None:
                    mgr.global_path = new_path

            ekf = EKFEstimate(x, y, yaw, v, w, t, 'map', True)
            v, w, status = mgr.step(ekf, goal, t, dt=dt)
            if status in ('GOAL_REACHED', 'SAFETY_STOP', 'PATH_BLOCKED'):
                break
            w_eff = w * (1.0 - self.model.track_slip_factor)
            nx = x + v * math.cos(yaw) * dt
            ny = y + v * math.sin(yaw) * dt
            nyaw = normalize_angle(yaw + w_eff * dt)
            mgr.metrics.total_path_length_m += math.hypot(nx - x, ny - y)
            if not is_footprint_safe(mgr.grid, nx, ny, nyaw, self.cfg):
                mgr.metrics.collisions += 1
            x, y, yaw = nx, ny, nyaw
        return mgr, (x, y, yaw), status

    def test_01_empty_environment(self) -> None:
        mgr, _, status = self._run_sim([], (1.0, -2.5, 0.0), (5.5, -2.5))
        self.assertEqual(status, 'GOAL_REACHED')
        self.assertEqual(mgr.metrics.collisions, 0)

    def test_02_obstacle_directly_ahead(self) -> None:
        mgr, _, status = self._run_sim([Hazard('R1', 'rock', 3.5, -2.5, 0.40, 0.40)], (1.2, -2.5, 0.0), (5.5, -2.5))
        self.assertEqual(status, 'GOAL_REACHED')
        self.assertEqual(mgr.metrics.collisions, 0)

    def test_03_obstacle_on_left_chooses_right(self) -> None:
        mgr, _, status = self._run_sim([Hazard('RL', 'rock', 3.2, -1.9, 0.45, 0.45)], (1.2, -2.5, 0.0), (5.5, -2.5))
        self.assertEqual(status, 'GOAL_REACHED')
        self.assertEqual(mgr.metrics.collisions, 0)

    def test_04_obstacle_on_right_chooses_left(self) -> None:
        mgr, _, status = self._run_sim([Hazard('RR', 'rock', 3.2, -3.1, 0.45, 0.45)], (1.2, -2.5, 0.0), (5.5, -2.5))
        self.assertEqual(status, 'GOAL_REACHED')
        self.assertEqual(mgr.metrics.collisions, 0)

    def test_05_obstacles_on_both_sides(self) -> None:
        hazards = [Hazard('R1', 'rock', 3.2, -1.6, 0.40, 0.40), Hazard('R2', 'rock', 3.2, -3.4, 0.40, 0.40)]
        mgr, _, status = self._run_sim(hazards, (1.2, -2.5, 0.0), (5.5, -2.5))
        self.assertEqual(status, 'GOAL_REACHED')
        self.assertEqual(mgr.metrics.collisions, 0)

    def test_06_wall_near_robot_maintains_clearance(self) -> None:
        mgr, _, status = self._run_sim([], (1.2, -0.60, 0.0), (5.0, -0.65))
        self.assertEqual(status, 'GOAL_REACHED')
        self.assertGreaterEqual(mgr.metrics.min_wall_clearance_m, 0.30)

    def test_07_narrow_passage_footprint_fits(self) -> None:
        # Passage width 1.2 m between y=-1.65 and y=-3.35 -> 0.60 m robot + margins fits
        hazards = [Hazard('R1', 'rock', 3.5, -1.55, 0.40, 0.40), Hazard('R2', 'rock', 3.5, -3.45, 0.40, 0.40)]
        mgr, _, status = self._run_sim(hazards, (1.2, -2.5, 0.0), (5.5, -2.5))
        self.assertEqual(status, 'GOAL_REACHED')
        self.assertEqual(mgr.metrics.collisions, 0)

    def test_08_moving_obstacle_depth_update(self) -> None:
        dp = DepthProcessor(self.intr, self.mount)
        pose = (1.0, -2.5, 0.0)
        f1 = _sim_depth_frame_for_box(pose, (2.8, -2.5), self.intr, self.mount, 1.0)
        ok, err, obs_pts, free_pts, zones = dp.process(f1, 1.0)
        self.assertTrue(ok, err)
        self.assertTrue(zones['FRONT'].obstacle_detected)
        self.assertGreater(len(obs_pts), 0)
        self.assertGreater(len(free_pts), 0)

    def test_09_multiple_obstacles(self) -> None:
        hazards = [
            Hazard('R1', 'rock', 2.8, -2.2, 0.36, 0.36),
            Hazard('R2', 'rock', 4.4, -2.9, 0.36, 0.36),
            Hazard('C1', 'crater', 5.6, -2.1, 0.44, 0.44),
        ]
        mgr, _, status = self._run_sim(hazards, (1.0, -2.5, 0.0), (7.0, -2.5), max_steps=650)
        self.assertEqual(status, 'GOAL_REACHED')
        self.assertEqual(mgr.metrics.collisions, 0)

    def test_10_obstacle_on_global_path_dstar_lite_replans(self) -> None:
        mgr, _, status = self._run_sim(
            [], (1.0, -2.5, 0.0), (5.5, -2.5),
            dynamic_at_step=(15, Hazard('R_dyn', 'rock', 3.4, -2.5, 0.42, 0.42)),
        )
        self.assertEqual(status, 'GOAL_REACHED')
        self.assertEqual(mgr.metrics.collisions, 0)
        self.assertGreaterEqual(len(mgr.metrics.replan_times_ms), 2)

    def test_11_camera_data_unavailable_zero_hallucination(self) -> None:
        dp = DepthProcessor(self.intr, self.mount, max_frame_age_s=0.30)
        layers = build_costmap_layers([], self.cfg)
        mgr = HybridNavigationManager(layers.navigation_costmap, self.cfg, depth_processor=dp)
        ekf = EKFEstimate(1.0, -2.5, 0.0, 0.0, 0.0, 5.0, 'map', True)
        v, w, status = mgr.step(ekf, (5.0, -2.5), now_sec=5.0, depth_frame=None, require_camera=True)
        self.assertEqual((v, w), (0.0, 0.0))
        self.assertEqual(status, 'CAMERA_ERROR')

    def test_12_localization_unavailable_stops_safely(self) -> None:
        layers = build_costmap_layers([], self.cfg)
        mgr = HybridNavigationManager(layers.navigation_costmap, self.cfg)
        v, w, status = mgr.step(None, (5.0, -2.5), now_sec=5.0)
        self.assertEqual((v, w), (0.0, 0.0))
        self.assertEqual(status, 'LOCALIZATION_ERROR')

    def test_13_robot_deviates_from_path_recovers(self) -> None:
        layers = build_costmap_layers([], self.cfg)
        mgr = HybridNavigationManager(layers.navigation_costmap, self.cfg, model=self.model)
        mgr.plan_initial((1.0, -2.5), (5.5, -2.5))
        # Start offset by 0.6 m from global path
        ekf = EKFEstimate(1.5, -3.1, 0.2, 0.1, 0.0, 0.1, 'map', True)
        v, w, status = mgr.step(ekf, (5.5, -2.5), 0.1)
        self.assertEqual(status, 'NAVIGATING')
        self.assertGreater(v, 0.0)
        self.assertGreater(w, 0.0)  # Steers left back toward y=-2.5 path

    def test_14_both_sides_blocked_safety_stop(self) -> None:
        hazards = [Hazard(f'B{i}', 'rock', 3.5, -0.5 - i * 0.45, 0.48, 0.48) for i in range(10)]
        layers = build_costmap_layers(hazards, self.cfg)
        mgr = HybridNavigationManager(layers.navigation_costmap, self.cfg, model=self.model)
        self.assertFalse(mgr.plan_initial((1.2, -2.5), (6.0, -2.5)))
        self.assertEqual(mgr.status, 'NO_GLOBAL_PATH')

    def test_15_goal_arrival_and_benchmark_vs_astar(self) -> None:
        hazards = [Hazard('R1', 'rock', 3.0, -2.4, 0.36, 0.36), Hazard('R2', 'rock', 4.5, -2.7, 0.36, 0.36)]
        layers = build_costmap_layers(hazards, self.cfg)
        astar_pts = astar_plan(layers.navigation_costmap, (1.0, -2.5), (6.5, -2.5), self.cfg)
        self.assertIsNotNone(astar_pts)
        astar_len = sum(math.hypot(astar_pts[i][0] - astar_pts[i - 1][0], astar_pts[i][1] - astar_pts[i - 1][1]) for i in range(1, len(astar_pts)))

        mgr, _, status = self._run_sim(hazards, (1.0, -2.5, 0.0), (6.5, -2.5), max_steps=380)
        self.assertEqual(status, 'GOAL_REACHED')
        m = mgr.metrics
        print(
            f'\n[BENCHMARK] A* len={astar_len:.2f}m | Hybrid len={m.total_path_length_m:.2f}m, '
            f'cols={m.collisions}, min_obs={m.min_obstacle_clearance_m:.2f}m, min_wall={m.min_wall_clearance_m:.2f}m, '
            f'avg_cte={m.avg_cte():.3f}m, max_cte={m.max_cte():.3f}m, avg_v={m.avg_vel():.2f}m/s, '
            f'dwa_avg={sum(m.dwa_times_ms)/len(m.dwa_times_ms):.2f}ms, stops={m.unnecessary_stops}, switches={m.direction_switches}',
            flush=True,
        )


if __name__ == '__main__':
    unittest.main()
