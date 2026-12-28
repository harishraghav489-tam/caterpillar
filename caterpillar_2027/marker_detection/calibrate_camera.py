"""Camera calibration utilities and pinhole intrinsic builder."""

from dataclasses import dataclass
import json
import math
from typing import List, Tuple


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsic matrix and distortion coefficients."""

    fx: float
    fy: float
    cx: float
    cy: float
    width_px: int
    height_px: int
    dist_coeffs: List[float]

    @classmethod
    def from_fov(
        cls, hfov_deg: float = 70.0, width_px: int = 1280, height_px: int = 720
    ) -> 'CameraIntrinsics':
        """Compute ideal pinhole intrinsics from horizontal FOV and resolution."""
        fx = (width_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(
            fx=fx,
            fy=fx,
            cx=width_px / 2.0,
            cy=height_px / 2.0,
            width_px=width_px,
            height_px=height_px,
            dist_coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
        )

    def save(self, path: str) -> None:
        """Save camera calibration to JSON."""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'CameraIntrinsics':
        """Load camera calibration from JSON."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(**data)


def calibrate_from_chessboard_images(
    image_paths: List[str],
    board_size: Tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
) -> CameraIntrinsics:
    """Calibrate camera from chessboard images using OpenCV."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2) * square_size_m

    obj_points, img_points = [], []
    img_shape = None
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_shape = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, board_size, None)
        if found:
            obj_points.append(objp)
            img_points.append(corners)

    if not obj_points or img_shape is None:
        raise RuntimeError('No valid chessboard corners detected in calibration images.')

    _, mtx, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, img_shape, None, None)
    return CameraIntrinsics(
        fx=float(mtx[0, 0]),
        fy=float(mtx[1, 1]),
        cx=float(mtx[0, 2]),
        cy=float(mtx[1, 2]),
        width_px=int(img_shape[0]),
        height_px=int(img_shape[1]),
        dist_coeffs=[float(v) for v in dist.flatten()],
    )
