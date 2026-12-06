"""Random subsets of ScanNet++-format scenes at fixed point counts, colour zeroed, for latency tests at sensor-like
point budgets (a Livox Mid-360 gives about 20 k points per 0.1 s frame). Normals and superpoints are recomputed on the
subset, as a robot would, and their CPU time is written to prep_seconds.json next to <dst>.

Usage: python scripts/make_subsets.py --src data/lidarnet/val --dst data/latency/val \
    --scenes cloud_01_room04 --counts 20000 50000 100000 200000
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from to_scannetpp import oriented_normals, superpoints


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--counts", nargs="+", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    prep = {}
    for s in a.scenes:
        coord = np.load(Path(a.src) / s / "coord.npy")
        for n in a.counts:
            if n > len(coord):
                continue
            keep = np.sort(np.random.default_rng(a.seed).choice(len(coord), n, replace=False))
            c = coord[keep]
            t0 = time.time()
            normal = oriented_normals(c)
            t1 = time.time()
            sp = superpoints(c, normal)
            t2 = time.time()
            out = Path(a.dst) / f"{s}_{n // 1000}k"
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "coord.npy", c)
            np.save(out / "color.npy", np.zeros((n, 3), np.uint8))
            np.save(out / "normal.npy", normal)
            np.save(out / "superpoint.npy", sp.astype(np.int64))
            prep[out.name] = dict(points=n, normals_s=round(t1 - t0, 3), superpoints_s=round(t2 - t1, 3))
            print(out.name, prep[out.name], flush=True)
    (Path(a.dst).parent / "prep_seconds.json").write_text(json.dumps(prep, indent=1))  # outside the scene folders


if __name__ == "__main__":
    main()
