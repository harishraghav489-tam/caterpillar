#!/usr/bin/env python3
"""Generate Gazebo Harmonic SDF world from arena.yaml."""

import argparse
import os
import sys

_PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from caterpillar_phase3.arena_generator import build_sdf_from_arena, load_arena_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate CAC 2027 SDF world from arena.yaml')
    parser.add_argument(
        '--config',
        default=os.path.join(_PKG_ROOT, 'config', 'arena.yaml'),
        help='Path to arena.yaml',
    )
    parser.add_argument(
        '--output',
        default=os.path.join(_PKG_ROOT, 'worlds', 'phase3_arena.sdf'),
        help='Output SDF path',
    )
    args = parser.parse_args()
    cfg = load_arena_config(args.config)
    sdf = build_sdf_from_arena(cfg)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write(sdf)
    print(f'Generated {args.output} (mode={cfg.get("mode", "REFERENCE")})')


if __name__ == '__main__':
    main()
