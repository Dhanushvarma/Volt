"""Build LiDAR-proxy variants of preprocessed SceneFun3D scenes (the .npy folders written by preprocess_scenefun3d.py).

Variants:
  nocolor        colour zeroed: RGB 0 for every point, so the colour feature is 0 after Volt's NormalizeColor (/255)
  sub25          a uniform random subset of the points (default 25%; seed from --seed and the scene id). Normals are
                 re-estimated from the kept points with the preprocessing settings, as a sparser scan would give.
                 crop_mask is rebuilt so the tester's benchmark masks still map to raw scan indices.
  nocolor_sub25  both
Arrays a variant leaves unchanged are symlinked to the source.

Usage: python scripts/make_lidar_proxy.py --src data/scenefun3d --dst data/scenefun3d_sub25 --variant sub25
"""

import argparse
import importlib.util
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "preprocess_scenefun3d", ROOT / "pointcept/datasets/preprocessing/scenefun3d/preprocess_scenefun3d.py"
)
_pre = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pre)
estimate_normals = _pre.estimate_normals  # radius 0.1 m, 100 neighbours, as in preprocessing

ARRAYS = ("coord", "color", "normal", "segment", "instance", "crop_mask")


def link(src, dst):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(os.path.relpath(src, dst.parent), dst)


def make_scene(src, dst, nocolor, ratio, seed):
    dst.mkdir(parents=True, exist_ok=True)
    coord = np.load(src / "coord.npy")
    n = len(coord)
    if ratio >= 1:
        for a in ARRAYS:
            if not (nocolor and a == "color"):
                link(src / f"{a}.npy", dst / f"{a}.npy")
        keep = slice(None)
        m = n
    else:
        rng = np.random.default_rng([seed, int(src.name)])
        keep = np.sort(rng.choice(n, size=int(round(n * ratio)), replace=False))
        m = len(keep)
        np.save(dst / "coord.npy", coord[keep])
        np.save(dst / "normal.npy", estimate_normals(coord[keep]))
        for a in ("segment", "instance"):
            np.save(dst / f"{a}.npy", np.load(src / f"{a}.npy")[keep])
        crop = np.load(src / "crop_mask.npy")
        raw_idx = np.flatnonzero(crop)
        assert len(raw_idx) == n, (src, len(raw_idx), n)
        new_crop = np.zeros_like(crop)
        new_crop[raw_idx[keep]] = True  # keep is sorted, so point order still follows raw order
        np.save(dst / "crop_mask.npy", new_crop)
        if not nocolor:
            np.save(dst / "color.npy", np.load(src / "color.npy")[keep])
    if nocolor:
        color = np.load(src / "color.npy", mmap_mode="r")
        np.save(dst / "color.npy", np.zeros((m, 3), dtype=color.dtype))
    return n, m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="dataset root with <split>/<scene>/*.npy")
    p.add_argument("--dst", required=True)
    p.add_argument("--variant", required=True, choices=["nocolor", "sub25", "nocolor_sub25"])
    p.add_argument("--ratio", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", default="val")
    a = p.parse_args()

    nocolor = a.variant.startswith("nocolor")
    ratio = a.ratio if "sub" in a.variant else 1.0
    scenes = sorted(d for d in (Path(a.src) / a.split).iterdir() if d.is_dir())
    tot_n = tot_m = 0
    for s in scenes:
        n, m = make_scene(s.resolve(), Path(a.dst) / a.split / s.name, nocolor, ratio, a.seed)
        tot_n, tot_m = tot_n + n, tot_m + m
        print(f"{s.name}: {n} -> {m} points ({m / n:.4f})", flush=True)
    print(f"{a.variant}: {len(scenes)} scenes, kept {tot_m}/{tot_n} points ({tot_m / tot_n:.4f})")


if __name__ == "__main__":
    main()
