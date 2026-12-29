"""Camera visibility simulation and persistent map-frame obstacle memory."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True)
class SimHazardTruth:
    """Simulated ground-truth hazard in arena map frame (hidden from planner)."""

    hazard_id: str
    hazard_type: str  # "rock" or "crater"
    x: float
    y: float
    length: float
    width: float


@dataclass(frozen=True)
class CameraDetection:
    """Detection in camera frame (and optical frame) before tf2 map transform."""

    hazard_id: str
    hazard_type: str
    rel_x: float          # Forward in camera_link (+X)
    rel_y: float          # Left in camera_link (+Y)
    optical_x: float      # Right in camera_optical_frame (+X = -rel_y)
    optical_y: float      # Down in camera_optical_frame (+Y = 0)
    optical_z: float      # Forward in camera_optical_frame (+Z = rel_x)
    distance_m: float
    bearing_rad: float
    length: float
    width: float
    confidence: float
    stamp_sec: float
    frame_id: str = 'camera_optical_frame'
    is_dummy: bool = True


@dataclass
class PersistentHazard:
    """Persistent obstacle stored in map frame with association & history."""

    hazard_id: str
    hazard_type: str
    center_x: float
    center_y: float
    length: float
    width: float
    first_seen_sec: float
    last_seen_sec: float
    confidence: float
    observations: int = 1


def simulate_front_camera_detections(
    cam_pose_map: Tuple[float, float, float],
    truth_hazards: List[SimHazardTruth],
    stamp_sec: float,
    detection_range: float = 3.0,
    horizontal_fov_deg: float = 90.0,
    min_range: float = 0.15,
) -> List[CameraDetection]:
    """Check footprint visibility (center + 4 corners) inside front camera FOV & range."""
    cx, cy, cyaw = cam_pose_map
    half_fov = math.radians(horizontal_fov_deg) / 2.0
    cos_y, sin_y = math.cos(cyaw), math.sin(cyaw)

    visible: List[CameraDetection] = []
    for h in truth_hazards:
        hl, hw = h.length / 2.0, h.width / 2.0
        sample_pts = [
            (h.x, h.y),
            (h.x + hl, h.y + hw),
            (h.x + hl, h.y - hw),
            (h.x - hl, h.y + hw),
            (h.x - hl, h.y - hw),
        ]
        # Any part of footprint visible inside [min_range, detection_range] & [-half_fov, +half_fov]
        part_visible = False
        for px, py in sample_pts:
            dx, dy = px - cx, py - cy
            d = math.hypot(dx, dy)
            if min_range <= d <= detection_range:
                bearing = normalize_angle(math.atan2(dy, dx) - cyaw)
                if abs(bearing) <= half_fov:
                    part_visible = True
                    break
        if not part_visible:
            continue

        # Transform hazard centre into camera_link (+X forward, +Y left)
        dx, dy = h.x - cx, h.y - cy
        rel_x = dx * cos_y + dy * sin_y
        rel_y = -dx * sin_y + dy * cos_y
        dist = math.hypot(rel_x, rel_y)
        bearing = math.atan2(rel_y, rel_x)
        conf = max(0.55, min(0.99, 1.0 - 0.10 * (dist / max(detection_range, 0.1))))

        # REP-103 camera_optical_frame: +X right (-rel_y), +Y down (0), +Z forward (rel_x)
        visible.append(
            CameraDetection(
                hazard_id=h.hazard_id,
                hazard_type=h.hazard_type,
                rel_x=rel_x,
                rel_y=rel_y,
                optical_x=-rel_y,
                optical_y=0.0,
                optical_z=rel_x,
                distance_m=dist,
                bearing_rad=bearing,
                length=h.length,
                width=h.width,
                confidence=conf,
                stamp_sec=stamp_sec,
            )
        )
    return visible


def optical_to_base_link_xy(optical_x: float, optical_z: float, cam_x: float, cam_y: float, cam_yaw: float) -> Tuple[float, float]:
    """Convert REP-103 camera_optical_frame (X right, Z forward) into base_link (X forward, Y left)."""
    cam_link_x = optical_z
    cam_link_y = -optical_x
    bx = cam_x + cam_link_x * math.cos(cam_yaw) - cam_link_y * math.sin(cam_yaw)
    by = cam_y + cam_link_x * math.sin(cam_yaw) + cam_link_y * math.cos(cam_yaw)
    return bx, by


class ObstacleMemory:
    """Persistent map-frame memory that merges repeated observations without enlarging boxes."""

    def __init__(self, association_radius_m: float = 0.70) -> None:
        self.association_radius_m = association_radius_m
        self.rocks: Dict[str, PersistentHazard] = {}
        self.craters: Dict[str, PersistentHazard] = {}
        self.excavated_holes: List[Tuple[float, float, float]] = []

    def update(
        self,
        hazard_type: str,
        map_x: float,
        map_y: float,
        length: float,
        width: float,
        confidence: float,
        stamp_sec: float,
        preferred_id: Optional[str] = None,
    ) -> Tuple[str, bool]:
        """Insert or merge a map-frame hazard observation. Returns (id, is_new)."""
        store = self.rocks if hazard_type == 'rock' else self.craters
        best_id = preferred_id if (preferred_id and preferred_id in store) else None
        best_dist = self.association_radius_m
        if best_id is None:
            for hid, existing in store.items():
                d = math.hypot(map_x - existing.center_x, map_y - existing.center_y)
                if d <= best_dist:
                    best_dist = d
                    best_id = hid

        if best_id is not None:
            ex = store[best_id]
            n = ex.observations + 1
            alpha = 1.0 / min(n, 10)
            ex.center_x = (1.0 - alpha) * ex.center_x + alpha * map_x
            ex.center_y = (1.0 - alpha) * ex.center_y + alpha * map_y
            # Bounded running average for dimensions (never monotonically enlarge)
            ex.length = (1.0 - alpha) * ex.length + alpha * length
            ex.width = (1.0 - alpha) * ex.width + alpha * width
            ex.last_seen_sec = stamp_sec
            ex.confidence = min(0.99, max(ex.confidence, confidence))
            ex.observations = n
            return best_id, False

        new_id = preferred_id if (preferred_id and preferred_id not in store) else f'{hazard_type}_{len(store) + 1}'
        store[new_id] = PersistentHazard(
            hazard_id=new_id,
            hazard_type=hazard_type,
            center_x=map_x,
            center_y=map_y,
            length=length,
            width=width,
            first_seen_sec=stamp_sec,
            last_seen_sec=stamp_sec,
            confidence=confidence,
            observations=1,
        )
        return new_id, True

    def all_hazards(self) -> List[PersistentHazard]:
        """Return all persistent rocks and craters."""
        return list(self.rocks.values()) + list(self.craters.values())
