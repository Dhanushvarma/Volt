"""Copies of ScanNet++-layout scenes with one constant colour, to test what to feed Volt when there is no colour.

Each copy links to the source scene's other arrays and gets a new color.npy filled with one value (0-255).

Usage:
  python scripts/recolor_scenes.py --src data/tiers_scenes/val --dst data/tiers_color/val --values 64 128 192 255
  python scripts/recolor_scenes.py --src data/lidarnet_nocolor/val --dst data/lidarnet_grey/val --values 128 --plain-names
"""

import argparse
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--values", type=int, nargs="+", required=True)
    p.add_argument("--scenes", nargs="+", help="scene names (default: all in --src)")
    p.add_argument("--plain-names", action="store_true", help="keep the scene names (one value only)")
    a = p.parse_args()
    assert not (a.plain_names and len(a.values) > 1)
    scenes = a.scenes or sorted(d.name for d in Path(a.src).iterdir() if d.is_dir())
    for s in scenes:
        src = (Path(a.src) / s).resolve()
        n = len(np.load(src / "coord.npy", mmap_mode="r"))
        for v in a.values:
            dst = Path(a.dst) / (s if a.plain_names else f"{s}_c{v:03d}")
            dst.mkdir(parents=True, exist_ok=True)
            for f in src.iterdir():
                if f.name != "color.npy" and not (dst / f.name).exists():
                    (dst / f.name).symlink_to(f)
            np.save(dst / "color.npy", np.full((n, 3), v, np.uint8))
    print(f"{len(scenes)} scenes x {len(a.values)} values -> {a.dst}")


if __name__ == "__main__":
    main()
