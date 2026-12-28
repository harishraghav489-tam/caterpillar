"""Render one full 2D simulation run as an animated GIF (and optional matplotlib)."""

import math
import os
import sys
from PIL import Image, ImageDraw

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from simulation.sim_runner import load_config, run_single_trial  # noqa: E402


def render_gif(output_path: str, seed: int = 1001, scale: int = 100) -> str:
    """Render a top-down 2D animation of one trial to an animated GIF."""
    config = load_config()
    result = run_single_trial(seed=seed, config=config)

    w_px = int(config['arena']['length_m'] * scale)
    h_px = int(config['arena']['width_m'] * scale)

    def to_px(wx: float, wy: float):
        return int(round(wx * scale)), int(round(-wy * scale))

    frames = []
    traj = result.trajectory
    stride = max(1, len(traj) // 90)
    sampled = traj[::stride] + [traj[-1]]

    for idx, (rx, ry, rh) in enumerate(sampled):
        img = Image.new('RGB', (w_px, h_px), (235, 220, 185))
        draw = ImageDraw.Draw(img)

        # Start zone (0..2, 0..-2)
        draw.rectangle([to_px(0.0, 0.0), to_px(2.0, -2.0)], outline=(50, 110, 210), width=3)
        # Excavation zone (7.5..9, 0..-5)
        draw.rectangle([to_px(7.5, 0.0), to_px(9.0, -5.0)], outline=(220, 120, 30), width=3)
        # Berm target
        bx, by = to_px(config['zones']['berm_target']['x'], config['zones']['berm_target']['y'])
        draw.ellipse([bx - 12, by - 12, bx + 12, by + 12], fill=(40, 170, 70))

        # Rocks & craters
        for r in config['obstacles']['rocks']:
            p0 = to_px(r['x'] - r['length'] / 2, r['y'] + r['width'] / 2)
            p1 = to_px(r['x'] + r['length'] / 2, r['y'] - r['width'] / 2)
            draw.rectangle([p0, p1], fill=(120, 95, 80))
        for c in config['obstacles']['craters']:
            cx, cy = to_px(c['x'], c['y'])
            rad = int(c['width'] * scale / 2)
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(80, 60, 50))

        # Markers on walls
        for mid, m in config['markers']['boards'].items():
            mx, my = to_px(m['x'], m['y'])
            draw.rectangle([mx - 6, my - 6, mx + 6, my + 6], fill=(20, 20, 20))

        # Planned paths
        for path in result.planned_paths:
            pts = [to_px(px, py) for px, py in path]
            if len(pts) > 1:
                draw.line(pts, fill=(0, 160, 220), width=2)

        # Rover 1.50 x 0.75 m oriented rectangle
        hl, hw = 0.75, 0.375
        cos_h, sin_h = math.cos(rh), math.sin(rh)
        corners = []
        for lx, ly in [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]:
            wx = rx + lx * cos_h - ly * sin_h
            wy = ry + lx * sin_h + ly * cos_h
            corners.append(to_px(wx, wy))
        draw.polygon(corners, fill=(240, 190, 20), outline=(40, 40, 40))

        # Front heading line
        fx, fy = to_px(rx + 0.75 * cos_h, ry + 0.75 * sin_h)
        cx, cy = to_px(rx, ry)
        draw.line([(cx, cy), (fx, fy)], fill=(200, 30, 30), width=3)

        frames.append(img)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=60,
        loop=0,
    )
    return output_path


if __name__ == '__main__':
    out = os.path.join(_ROOT, 'simulation', 'sample_run.gif')
    print('Saved animation:', render_gif(out))
