"""Unit tests for marker_detection (printable markers, intrinsics, pose, 20-frame avg)."""

import math
import os
import random
import sys
import tempfile
import unittest
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from marker_detection.calibrate_camera import CameraIntrinsics
from marker_detection.detect_markers import MarkerObservation
from marker_detection.generate_markers import generate_all_markers
from marker_detection.pose_estimator import (
    MarkerBoard,
    RoverPose,
    average_pose_frames,
    estimate_pose_multi_marker,
    pose_from_single_marker,
    simulate_camera_observations,
)


class TestMarkerDetection(unittest.TestCase):
    """Tests for marker generation, camera intrinsics, and multi-marker pose."""

    def setUp(self) -> None:
        self.boards = {
            0: MarkerBoard(0, 'Left Wall Lower', 0.0, -1.5, 0.0),
            1: MarkerBoard(1, 'Top Wall', 1.5, 0.0, -math.pi / 2.0),
            2: MarkerBoard(2, 'Left Wall Upper', 0.0, -0.5, 0.0),
        }

    def test_printable_markers_exact_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = generate_all_markers(tmpdir, [0, 1, 2], 0.20, 0.25, dpi=300)
            self.assertEqual(set(out.keys()), {0, 1, 2})
            for mid, paths in out.items():
                self.assertTrue(os.path.exists(paths['png']))
                self.assertTrue(os.path.exists(paths['pdf']))
                with Image.open(paths['png']) as img:
                    # 0.25 m = 9.84252 inches -> 2953 px at 300 DPI
                    self.assertEqual(img.size, (2953, 2953))

    def test_camera_intrinsics_fov(self) -> None:
        intr = CameraIntrinsics.from_fov(hfov_deg=70.0, width_px=1280, height_px=720)
        expected_fx = 640.0 / math.tan(math.radians(35.0))
        self.assertAlmostEqual(intr.fx, expected_fx, places=4)
        self.assertEqual(intr.cx, 640.0)
        self.assertEqual(intr.cy, 360.0)

    def test_single_and_multi_marker_pose_recovery(self) -> None:
        true_pose = RoverPose(x=1.4, y=-1.0, heading_rad=math.radians(170.0))
        obs = simulate_camera_observations(true_pose, self.boards, hfov_deg=70.0)
        self.assertGreaterEqual(len(obs), 2)
        for o in obs:
            p = pose_from_single_marker(o, self.boards[o.marker_id])
            self.assertAlmostEqual(p.x, true_pose.x, places=5)
            self.assertAlmostEqual(p.y, true_pose.y, places=5)
            self.assertAlmostEqual(p.heading_rad, true_pose.heading_rad, places=5)

        fused = estimate_pose_multi_marker(obs, self.boards)
        self.assertIsNotNone(fused)
        self.assertAlmostEqual(fused.x, true_pose.x, places=5)
        self.assertAlmostEqual(fused.y, true_pose.y, places=5)

    def test_20_frame_averaging_reduces_noise(self) -> None:
        rng = random.Random(42)
        true_pose = RoverPose(x=1.2, y=-1.1, heading_rad=math.radians(160.0))
        base_obs = simulate_camera_observations(true_pose, self.boards, hfov_deg=70.0)
        frames = []
        for _ in range(20):
            noisy_frame = [
                MarkerObservation(
                    marker_id=o.marker_id,
                    distance_m=o.distance_m + rng.gauss(0.0, 0.04),
                    bearing_rad=o.bearing_rad + rng.gauss(0.0, 0.02),
                    marker_rel_yaw_rad=o.marker_rel_yaw_rad + rng.gauss(0.0, 0.02),
                )
                for o in base_obs
            ]
            frames.append(noisy_frame)

        avg = average_pose_frames(frames, self.boards)
        self.assertIsNotNone(avg)
        self.assertLess(math.hypot(avg.x - true_pose.x, avg.y - true_pose.y), 0.03)
        self.assertLess(abs(avg.heading_rad - true_pose.heading_rad), 0.03)


if __name__ == '__main__':
    unittest.main()
