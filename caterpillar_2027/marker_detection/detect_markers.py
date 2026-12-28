"""ArUco marker detection (live camera frame or simulated observation)."""

from dataclasses import dataclass
import math
from typing import List

from .calibrate_camera import CameraIntrinsics


@dataclass(frozen=True)
class MarkerObservation:
    """Single-frame observation of a marker relative to the rover's front camera."""

    marker_id: int
    distance_m: float
    bearing_rad: float        # Angle in camera horizontal plane (+left, -right)
    marker_rel_yaw_rad: float # Marker normal angle relative to camera optical axis


def detect_markers_in_image(
    image,
    intrinsics: CameraIntrinsics,
    marker_size_m: float = 0.20,
) -> List[MarkerObservation]:
    """Detect DICT_4X4_50 markers in an OpenCV image and estimate relative pose."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:
        return []

    cam_mtx = np.array(
        [[intrinsics.fx, 0.0, intrinsics.cx], [0.0, intrinsics.fy, intrinsics.cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.array(intrinsics.dist_coeffs, dtype=np.float64)
    half = marker_size_m / 2.0
    obj_pts = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )

    observations: List[MarkerObservation] = []
    for mid_arr, corner in zip(ids, corners):
        ok, rvec, tvec = cv2.solvePnP(obj_pts, corner.reshape(4, 2), cam_mtx, dist)
        if not ok:
            continue
        tx, _, tz = float(tvec[0, 0]), float(tvec[1, 0]), float(tvec[2, 0])
        dist_m = math.hypot(tx, tz)
        bearing_rad = math.atan2(-tx, tz)
        rot_mtx, _ = cv2.Rodrigues(rvec)
        # Marker +Z points out of the board; project into horizontal (X, Z) camera plane
        nz_x, nz_z = float(rot_mtx[0, 2]), float(rot_mtx[2, 2])
        rel_yaw = math.atan2(-nz_x, nz_z)
        observations.append(
            MarkerObservation(
                marker_id=int(mid_arr[0]),
                distance_m=dist_m,
                bearing_rad=bearing_rad,
                marker_rel_yaw_rad=rel_yaw,
            )
        )
    return observations
