"""Generate printable DICT_4X4_50 ArUco marker boards at exact physical size."""

import os
from typing import Dict, List
from PIL import Image


# Standard 4x4 bit payloads (row-major, 1=white, 0=black) for DICT_4X4_50 IDs 0, 1, 2
_DICT_4X4_50_FALLBACK: Dict[int, List[List[int]]] = {
    0: [
        [1, 0, 1, 1],
        [0, 1, 0, 1],
        [0, 0, 1, 1],
        [0, 0, 1, 0],
    ],
    1: [
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [1, 0, 0, 1],
        [0, 1, 0, 1],
    ],
    2: [
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [0, 1, 1, 0],
    ],
}


def _render_aruco_6x6(marker_id: int) -> List[List[int]]:
    """Return 6x6 binary grid (0=black, 1=white) using cv2.aruco or fallback."""
    try:
        import cv2  # type: ignore

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        img_arr = cv2.aruco.generateImageMarker(aruco_dict, marker_id, 6)
        return [[1 if int(img_arr[r, c]) > 127 else 0 for c in range(6)] for r in range(6)]
    except Exception:
        if marker_id not in _DICT_4X4_50_FALLBACK:
            raise ValueError(f'Fallback only supports IDs 0, 1, 2 (got {marker_id}).')
        inner = _DICT_4X4_50_FALLBACK[marker_id]
        grid = [[0] * 6 for _ in range(6)]
        for r in range(4):
            for c in range(4):
                grid[r + 1][c + 1] = inner[r][c]
        return grid


def generate_printable_marker(
    marker_id: int,
    output_dir: str,
    black_square_m: float = 0.20,
    board_size_m: float = 0.25,
    dpi: int = 300,
) -> Dict[str, str]:
    """Generate exact-size PNG and PDF files for a single marker board."""
    os.makedirs(output_dir, exist_ok=True)
    inches_per_m = 39.37007874015748
    board_px = int(round(board_size_m * inches_per_m * dpi))
    black_px = int(round(black_square_m * inches_per_m * dpi))
    margin_px = (board_px - black_px) // 2

    grid = _render_aruco_6x6(marker_id)
    canvas = Image.new('L', (board_px, board_px), 255)
    cell_px = black_px / 6.0

    pixels = canvas.load()
    for r in range(6):
        y0 = margin_px + int(round(r * cell_px))
        y1 = margin_px + int(round((r + 1) * cell_px))
        for c in range(6):
            val = 255 if grid[r][c] == 1 else 0
            x0 = margin_px + int(round(c * cell_px))
            x1 = margin_px + int(round((c + 1) * cell_px))
            for py in range(y0, min(y1, board_px)):
                for px in range(x0, min(x1, board_px)):
                    pixels[px, py] = val

    png_path = os.path.join(output_dir, f'aruco_id_{marker_id}_250mm.png')
    pdf_path = os.path.join(output_dir, f'aruco_id_{marker_id}_250mm.pdf')
    canvas.save(png_path, dpi=(dpi, dpi))
    canvas.convert('RGB').save(pdf_path, resolution=float(dpi))
    return {'png': png_path, 'pdf': pdf_path}


def generate_all_markers(
    output_dir: str,
    marker_ids: List[int] = (0, 1, 2),
    black_square_m: float = 0.20,
    board_size_m: float = 0.25,
    dpi: int = 300,
) -> Dict[int, Dict[str, str]]:
    """Generate printable PNG and PDF files for all requested marker IDs."""
    return {
        mid: generate_printable_marker(
            mid, output_dir, black_square_m=black_square_m, board_size_m=board_size_m, dpi=dpi
        )
        for mid in marker_ids
    }
