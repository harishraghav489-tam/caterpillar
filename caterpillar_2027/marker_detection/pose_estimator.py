"""Multi-marker rover pose solver and 20-frame averaging."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

from .detect_markers import MarkerObservation


@dataclass(frozen=True)
class MarkerBoard:
    """Known wall-mounted marker pose in the arena frame."""

    marker_id: int
    name: str
    x: float
    y: float
    normal_yaw_rad: float  # Outward normal direction of the marker board


@dataclass(frozen=True)
class RoverPose:
    """2D rover pose (x, y, heading_rad) in the arena frame."""

    x: float
    y: float
    heading_rad: float


def normalize_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def circular_mean(angles: List[float], weights: Optional[List[float]] = None) -> float:
    """Compute weighted circular mean of angles in radians."""
    if not angles:
        raise ValueError('Cannot compute circular mean of empty list.')
    if weights is None:
        weights = [1.0] * len(angles)
    sin_sum = sum(w * math.sin(a) for a, w in zip(angles, weights))
    cos_sum = sum(w * math.cos(a) for a, w in zip(angles, weights))
    return math.atan2(sin_sum, cos_sum)


def pose_from_single_marker(
    obs: MarkerObservation,
    board: MarkerBoard,
    camera_mount_x: float = 0.0,
    camera_mount_y: float = 0.0,
) -> RoverPose:
    """Recover arena (x, y, heading) from one marker observation."""
    # Board outward normal is board.normal_yaw_rad; camera looks along heading_rad.
    # Vector from marker to camera has world angle: board.normal_yaw_rad - obs.marker_rel_yaw_rad?
    # Using exact geometry: marker normal in camera frame is atan2(-nz_x, nz_z) = obs.marker_rel_yaw_rad,
    # where pi means marker faces straight back at camera.
    heading_rad = normalize_angle(
        board.normal_yaw_rad + math.pi - obs.marker_rel_yaw_rad
    )
    # Ray from camera to marker in world frame has angle (heading_rad + obs.bearing_rad)
    ray_world = heading_rad + obs.bearing_rad
    cam_x = board.x - obs.distance_m * math.cos(ray_world)
    cam_y = board.y - obs.distance_m * math.sin(ray_world)

    cos_h = math.cos(heading_rad)
    sin_h = math.sin(heading_rad)
    rover_x = cam_x - (camera_mount_x * cos_h - camera_mount_y * sin_h)
    rover_y = cam_y - (camera_mount_x * sin_h + camera_mount_y * cos_h)
    return RoverPose(x=rover_x, y=rover_y, heading_rad=heading_rad)


def estimate_pose_multi_marker(
    observations: List[MarkerObservation],
    boards: Dict[int, MarkerBoard],
    camera_mount_x: float = 0.0,
    camera_mount_y: float = 0.0,
) -> Optional[RoverPose]:
    """Combine all visible markers together using inverse-distance weighting."""
    valid = [(obs, boards[obs.marker_id]) for obs in observations if obs.marker_id in boards]
    if not valid:
        return None

    poses: List[RoverPose] = []
    weights: List[float] = []
    for obs, board in valid:
        poses.append(pose_from_single_marker(obs, board, camera_mount_x, camera_mount_y))
        weights.append(1.0 / max(obs.distance_m, 0.25))

    total_w = sum(weights)
    avg_x = sum(w * p.x for w, p in zip(weights, poses)) / total_w
    avg_y = sum(w * p.y for w, p in zip(weights, poses)) / total_w
    avg_h = circular_mean([p.heading_rad for p in poses], weights)
    return RoverPose(x=avg_x, y=avg_y, heading_rad=avg_h)


def average_pose_frames(frames: List[List[MarkerObservation]], boards: Dict[int, MarkerBoard],
                        camera_mount_x: float = 0.0, camera_mount_y: float = 0.0) -> Optional[RoverPose]:
    """Average pose estimates across multiple frames (e.g., 20 frames)."""
    frame_poses: List[RoverPose] = []
    for obs_list in frames:
        p = estimate_pose_multi_marker(obs_list, boards, camera_mount_x, camera_mount_y)
        if p is not None:
            frame_poses.append(p)
    if not frame_poses:
        return None

    n = len(frame_poses)
    return RoverPose(
        x=sum(p.x for p in frame_poses) / n,
        y=sum(p.y for p in frame_poses) / n,
        heading_rad=circular_mean([p.heading_rad for p in frame_poses]),
    )


def simulate_camera_observations(
    true_pose: RoverPose,
    boards: Dict[int, MarkerBoard],
    hfov_deg: float = 70.0,
    max_range_m: float = 8.0,
    camera_mount_x: float = 0.0,
    camera_mount_y: float = 0.0,
) -> List[MarkerObservation]:
    """Generate ideal camera observations for all markers inside the 70 deg FOV."""
    half_fov = math.radians(hfov_deg) / 2.0
    cos_h = math.cos(true_pose.heading_rad)
    sin_h = math.sin(true_pose.heading_rad)
    cam_x = true_pose.x + camera_mount_x * cos_h - camera_mount_y * sin_h
    cam_y = true_pose.y + camera_mount_x * sin_h + camera_mount_y * cos_h

    obs_list: List[MarkerObservation] = []
    for mid, board in boards.items():
        dx = board.x - cam_x
        dy = board.y - cam_y
        dist = math.hypot(dx, dy)
        if dist < 0.15 or dist > max_range_m:
            continue

        # Check camera FOV
        ray_world = math.atan2(dy, dx)
        bearing = normalize_angle(ray_world - true_pose.heading_rad)
        if abs(bearing) > half_fov:
            continue

        # Check that camera is in front of the marker board (dot product > 0)
        to_cam_x, to_cam_y = -dx / dist, -dy / dist
        norm_x, norm_y = math.cos(board.normal_yaw_rad), math.sin(board.normal_yaw_rad)
        if (to_cam_x * norm_x + to_cam_y * norm_y) <= 0.05:
            continue

        marker_rel_yaw = normalize_angle(board.normal_yaw_rad + math.pi - true_pose.heading_rad)
        obs_list.append(
            MarkerObservation(
                marker_id=mid,
                distance_m=dist,
                bearing_rad=bearing,
                marker_rel_yaw_rad=marker_rel_yaw,
            )
        )
    return obs_list
