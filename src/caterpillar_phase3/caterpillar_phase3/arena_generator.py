"""Arena generator for CAC 2027 (REFERENCE, RANDOM, DYNAMIC modes + physical craters)."""

import math
import os
import random
from typing import Dict, List, Tuple
import yaml


def load_arena_config(yaml_path: str) -> Dict:
    """Load central arena.yaml configuration."""
    with open(yaml_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _in_zone(x: float, y: float, r: float, zone: Dict) -> bool:
    """Return True if circle (x, y, r) overlaps axis-aligned zone dict."""
    return (
        x + r >= float(zone['x_min'])
        and x - r <= float(zone['x_max'])
        and y + r >= float(zone['y_min'])
        and y - r <= float(zone['y_max'])
    )


def _in_berm(x: float, y: float, r: float, berm: Dict) -> bool:
    """Return True if circle (x, y, r) overlaps the designated berm target."""
    bx, by = float(berm['x']), float(berm['y'])
    hl, hw = float(berm['length']) / 2.0, float(berm['width']) / 2.0
    return (
        x + r >= bx - hl
        and x - r <= bx + hl
        and y + r >= by - hw
        and y - r <= by + hw
    )


def generate_random_hazards(
    cfg: Dict,
    seed: int,
    num_rocks: int = 6,
    num_craters: int = 4,
) -> Tuple[List[Dict], List[Dict]]:
    """Generate non-overlapping random rocks & craters outside start zone and berm."""
    rng = random.Random(seed)
    start_zone = cfg['starting_zone']
    berm = cfg['berm']
    x_min, x_max = 2.2, 7.3   # Obstacle zone travel region (2.0..7.5 with margin)
    y_min, y_max = -4.6, -0.4

    placed: List[Tuple[float, float, float]] = []
    rocks: List[Dict] = []
    craters: List[Dict] = []

    def try_place(radius: float) -> Tuple[float, float]:
        for _ in range(500):
            x = rng.uniform(x_min, x_max)
            y = rng.uniform(y_min, y_max)
            if _in_zone(x, y, radius + 0.15, start_zone):
                continue
            if _in_berm(x, y, radius + 0.15, berm):
                continue
            if any(math.hypot(x - px, y - py) < (radius + pr + 0.45) for px, py, pr in placed):
                continue
            placed.append((x, y, radius))
            return round(x, 2), round(y, 2)
        raise RuntimeError('Could not place random hazard without overlap.')

    for i in range(1, num_rocks + 1):
        diam = round(rng.uniform(0.30, 0.40), 2)
        x, y = try_place(diam / 2.0)
        rocks.append({'id': f'R_rand_{i}', 'x': x, 'y': y, 'diameter': diam, 'height': round(rng.uniform(0.24, 0.34), 2)})

    for i in range(1, num_craters + 1):
        diam = round(rng.uniform(0.40, 0.50), 2)
        x, y = try_place(diam / 2.0)
        craters.append({'id': f'C_rand_{i}', 'x': x, 'y': y, 'diameter': diam, 'depth': round(rng.uniform(0.08, 0.15), 2)})

    return rocks, craters


def get_hazards_for_mode(cfg: Dict) -> Tuple[List[Dict], List[Dict]]:
    """Return (rocks, craters) according to arena.yaml mode (REFERENCE, RANDOM, DYNAMIC)."""
    mode = str(cfg.get('mode', 'REFERENCE')).upper()
    if mode == 'RANDOM':
        return generate_random_hazards(cfg, int(cfg.get('random_seed', 42)))
    return list(cfg.get('rocks', [])), list(cfg.get('craters', []))


def _build_carved_floor_boxes(
    length: float, width: float, thickness: float, craters: List[Dict], cell: float = 0.10
) -> str:
    """Run-length-encode 0.10 m floor strips, cutting physical openings for each crater."""
    nx = int(round(length / cell))
    ny = int(round(width / cell))
    origin_x, origin_y = 0.0, -width
    mu = 0.85

    def is_crater_cell(cx: float, cy: float) -> bool:
        for c in craters:
            if math.hypot(cx - float(c['x']), cy - float(c['y'])) <= float(c['diameter']) / 2.0:
                return True
        return False

    parts: List[str] = []
    idx = 0
    for gy in range(ny):
        cy = origin_y + (gy + 0.5) * cell
        run_start = None
        for gx in range(nx + 1):
            in_solid = False
            if gx < nx:
                cx = origin_x + (gx + 0.5) * cell
                in_solid = not is_crater_cell(cx, cy)
            if in_solid and run_start is None:
                run_start = gx
            elif not in_solid and run_start is not None:
                seg_len = (gx - run_start) * cell
                seg_x = origin_x + (run_start + gx) * 0.5 * cell
                cz = -thickness / 2.0
                parts.append(
                    f'        <collision name="floor_c_{idx}"><pose>{seg_x:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose>'
                    f'<geometry><box><size>{seg_len:.3f} {cell:.3f} {thickness:.3f}</size></box></geometry>'
                    f'<surface><friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction></surface></collision>\n'
                    f'        <visual name="floor_v_{idx}"><pose>{seg_x:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose>'
                    f'<geometry><box><size>{seg_len:.3f} {cell:.3f} {thickness:.3f}</size></box></geometry>'
                    f'<material><ambient>0.78 0.67 0.47 1</ambient><diffuse>0.78 0.67 0.47 1</diffuse></material></visual>'
                )
                idx += 1
                run_start = None
    return '\n'.join(parts)


def build_sdf_from_arena(cfg: Dict) -> str:
    """Generate Gazebo Harmonic SDF world from arena.yaml (with physical recessed craters)."""
    arena = cfg['arena']
    length = float(arena['length'])
    width = float(arena['width'])
    thickness = float(arena['thickness'])
    sz = cfg['starting_zone']
    cz = cfg['construction_zone']
    ez = cfg['excavation_zone']
    berm = cfg['berm']
    rocks, craters = get_hazards_for_mode(cfg)

    floor_boxes = _build_carved_floor_boxes(length, width, thickness, craters)

    def zone_box(name: str, zdict: Dict, rgba: List[float]) -> str:
        zx = 0.5 * (float(zdict['x_min']) + float(zdict['x_max']))
        zy = 0.5 * (float(zdict['y_min']) + float(zdict['y_max']))
        zl = float(zdict['x_max']) - float(zdict['x_min'])
        zw = float(zdict['y_max']) - float(zdict['y_min'])
        r, g, b, a = rgba
        return (
            f'    <model name="{name}"><static>true</static><pose>{zx:.3f} {zy:.3f} 0.002 0 0 0</pose>\n'
            f'      <link name="link"><visual name="vis"><geometry><box><size>{zl:.3f} {zw:.3f} 0.004</size></box></geometry>'
            f'<material><ambient>{r} {g} {b} {a}</ambient><diffuse>{r} {g} {b} {a}</diffuse></material></visual></link></model>'
        )

    rock_models = []
    for rk in rocks:
        d = float(rk['diameter'])
        h = float(rk['height'])
        rock_models.append(
            f'    <model name="{rk["id"]}"><static>true</static><pose>{rk["x"]} {rk["y"]} {h/2.0:.3f} 0 0 0</pose>\n'
            f'      <link name="link">'
            f'<collision name="col"><geometry><cylinder><radius>{d/2.0:.3f}</radius><length>{h:.3f}</length></cylinder></geometry></collision>'
            f'<visual name="vis"><geometry><cylinder><radius>{d/2.0:.3f}</radius><length>{h:.3f}</length></cylinder></geometry>'
            f'<material><ambient>0.45 0.46 0.48 1</ambient><diffuse>0.45 0.46 0.48 1</diffuse></material></visual>'
            f'</link></model>'
        )

    crater_models = []
    for cr in craters:
        d = float(cr['diameter'])
        depth = float(cr['depth'])
        bottom_t = max(0.05, thickness - depth)
        bottom_z = -depth - bottom_t / 2.0
        crater_models.append(
            f'    <model name="{cr["id"]}"><static>true</static><pose>{cr["x"]} {cr["y"]} 0 0 0 0</pose>\n'
            f'      <link name="link">'
            f'<collision name="col"><pose>0 0 {bottom_z:.3f} 0 0 0</pose><geometry><cylinder><radius>{d/2.0 + 0.05:.3f}</radius><length>{bottom_t:.3f}</length></cylinder></geometry></collision>'
            f'<visual name="vis"><pose>0 0 {bottom_z:.3f} 0 0 0</pose><geometry><cylinder><radius>{d/2.0 + 0.05:.3f}</radius><length>{bottom_t:.3f}</length></cylinder></geometry>'
            f'<material><ambient>0.42 0.34 0.22 1</ambient><diffuse>0.42 0.34 0.22 1</diffuse></material></visual>'
            f'</link></model>'
        )

    bx, by = float(berm['x']), float(berm['y'])
    bl, bw = float(berm['length']), float(berm['width'])

    return f'''<?xml version="1.0" ?>
<sdf version="1.8">
  <world name="cac_2027_arena">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>4.5 -2.5 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.85 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.3 0.3 -0.9</direction>
    </light>

    <!-- Carved 9x5 m sand-coloured rigid floor (physical crater openings cut out) -->
    <model name="arena_floor">
      <static>true</static>
      <link name="floor_link">
{floor_boxes}
      </link>
    </model>

    <!-- Perimeter walls around (0..9, -5..0) -->
    <model name="arena_walls">
      <static>true</static>
      <link name="walls_link">
        <collision name="top_c"><pose>4.5 0.025 0.15 0 0 0</pose><geometry><box><size>9.1 0.05 0.30</size></box></geometry></collision>
        <visual name="top_v"><pose>4.5 0.025 0.15 0 0 0</pose><geometry><box><size>9.1 0.05 0.30</size></box></geometry><material><ambient>0.6 0.5 0.35 0.5</ambient><diffuse>0.6 0.5 0.35 0.5</diffuse></material></visual>
        <collision name="bot_c"><pose>4.5 -5.025 0.15 0 0 0</pose><geometry><box><size>9.1 0.05 0.30</size></box></geometry></collision>
        <visual name="bot_v"><pose>4.5 -5.025 0.15 0 0 0</pose><geometry><box><size>9.1 0.05 0.30</size></box></geometry><material><ambient>0.6 0.5 0.35 0.5</ambient><diffuse>0.6 0.5 0.35 0.5</diffuse></material></visual>
        <collision name="left_c"><pose>-0.025 -2.5 0.15 0 0 0</pose><geometry><box><size>0.05 5.0 0.30</size></box></geometry></collision>
        <visual name="left_v"><pose>-0.025 -2.5 0.15 0 0 0</pose><geometry><box><size>0.05 5.0 0.30</size></box></geometry><material><ambient>0.6 0.5 0.35 0.5</ambient><diffuse>0.6 0.5 0.35 0.5</diffuse></material></visual>
        <collision name="right_c"><pose>9.025 -2.5 0.15 0 0 0</pose><geometry><box><size>0.05 5.0 0.30</size></box></geometry></collision>
        <visual name="right_v"><pose>9.025 -2.5 0.15 0 0 0</pose><geometry><box><size>0.05 5.0 0.30</size></box></geometry><material><ambient>0.6 0.5 0.35 0.5</ambient><diffuse>0.6 0.5 0.35 0.5</diffuse></material></visual>
      </link>
    </model>

{zone_box("starting_zone", sz, sz["color_rgba"])}
{zone_box("construction_zone", cz, cz["color_rgba"])}
{zone_box("excavation_zone", ez, ez["color_rgba"])}

    <!-- Visual-only Berm Target markings inside Construction Zone -->
    <model name="berm_target_markings">
      <static>true</static>
      <pose>{bx:.3f} {by:.3f} 0.004 0 0 0</pose>
      <link name="link">
        <visual name="red_border"><geometry><box><size>{bl:.3f} {bw:.3f} 0.002</size></box></geometry><material><ambient>0.85 0.15 0.15 1</ambient><diffuse>0.85 0.15 0.15 1</diffuse></material></visual>
        <visual name="white_region"><pose>0 0 0.001 0 0 0</pose><geometry><box><size>{bl-0.06:.3f} {bw-0.06:.3f} 0.002</size></box></geometry><material><ambient>0.96 0.96 0.96 1</ambient><diffuse>0.96 0.96 0.96 1</diffuse></material></visual>
        <visual name="green_berm"><pose>0 0 0.002 0 0 0</pose><geometry><cylinder><radius>{min(bl, bw)*0.38:.3f}</radius><length>0.002</length></cylinder></geometry><material><ambient>0.2 0.75 0.3 1</ambient><diffuse>0.2 0.75 0.3 1</diffuse></material></visual>
        <visual name="centre_marker"><pose>0 0 0.003 0 0 0</pose><geometry><cylinder><radius>0.06</radius><length>0.003</length></cylinder></geometry><material><ambient>0.95 0.1 0.1 1</ambient><diffuse>0.95 0.1 0.1 1</diffuse></material></visual>
      </link>
    </model>

{chr(10).join(rock_models)}

{chr(10).join(crater_models)}
  </world>
</sdf>
'''
