"""Write a point cloud in the format Volt's ScanNet++ checkpoints read (ScanNetPPDataset), for zero-shot tests.

Input: a PLY file (x, y, z and optional red, green, blue, sem, ins; e.g. LiDAR-Net) or a SceneFun3D scene folder from
Volt's preprocessing (coord.npy, color.npy, segment.npy, instance.npy). Output folder <dst>/<name>:
  coord, color        one point per --voxel cell (the first point, so all points are real); colour 0 with --no-color
  normal              re-estimated (radius 0.1 m, 100 neighbours, as in the SceneFun3D preprocessing) and turned to
                      face the cloud's centre at mid-height. ScanNet++ normals come from meshes and face the room;
                      raw estimates have random signs, which also breaks up superpoints
  superpoint          pointseg.segment_point on a kNN graph (defaults as in the ScanNet++ preprocessing)
  index               each kept point's index in the input, to map results back
  gt_sem, gt_ins      the input's own labels, if any (names the dataset class ignores)

Usage:
  python -I scripts/to_scannetpp.py --ply ~/Downloads/living/cloud_01_room04.ply --dst data/lidarnet/val --voxel 0.02
  python scripts/to_scannetpp.py --sf3d data/scenefun3d/val/467115 --dst data/sf3d_as_scannetpp/val --voxel 0.01
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, also under python -I


def read_ply(path):
    from plyfile import PlyData

    v = PlyData.read(str(path))["vertex"]
    names = v.data.dtype.names
    out = dict(coord=np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32))
    if {"red", "green", "blue"} <= set(names):
        out["color"] = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.uint8)
    for src, dst in (("sem", "gt_sem"), ("ins", "gt_ins")):
        if src in names:
            out[dst] = np.asarray(v[src]).astype(np.int32)
    return out


def read_sf3d(folder):
    d = Path(folder)
    out = dict(coord=np.load(d / "coord.npy").astype(np.float32), color=np.load(d / "color.npy"))
    out["gt_sem"], out["gt_ins"] = np.load(d / "segment.npy"), np.load(d / "instance.npy")
    return out


def voxel_first(coord, size):
    keys = np.floor((coord - coord.min(0)) / size).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return np.sort(first)


def oriented_normals(coord):
    import open3d as o3d

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(coord.astype(np.float64)))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=100))
    n = np.asarray(pcd.normals)
    lo, hi = np.percentile(coord, 2, axis=0), np.percentile(coord, 98, axis=0)
    centre = (lo + hi) / 2
    flip = np.einsum("ij,ij->i", n, centre - coord) < 0
    n[flip] *= -1
    return n.astype(np.float32)


def superpoints(coord, normal, k=8, kthr=0.01, min_verts=20):
    import pointseg
    import torch
    from scipy.spatial import cKDTree

    _, nbr = cKDTree(coord).query(coord, k=k + 1, workers=-1)
    a = np.repeat(np.arange(len(coord)), k)
    edges = np.unique(np.sort(np.stack([a, nbr[:, 1:].reshape(-1)], 1), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    return pointseg.segment_point(
        torch.from_numpy(np.ascontiguousarray(coord, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(normal, dtype=np.float32)),
        torch.from_numpy(edges.astype(np.int64)),
        kThresh=kthr,
        segMinVerts=min_verts,
    ).numpy()


def main():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ply", help="PLY file")
    src.add_argument("--sf3d", help="SceneFun3D scene folder from Volt's preprocessing")
    p.add_argument("--dst", required=True, help="output root; the scene goes to <dst>/<name>")
    p.add_argument("--name", help="scene name (default: input file or folder name)")
    p.add_argument("--voxel", type=float, default=0.01)
    p.add_argument("--no-color", action="store_true")
    a = p.parse_args()

    data = read_ply(a.ply) if a.ply else read_sf3d(a.sf3d)
    name = a.name or Path(a.ply or a.sf3d).stem
    keep = voxel_first(data["coord"], a.voxel)
    coord = data["coord"][keep]
    color = data.get("color", np.zeros((len(data["coord"]), 3), np.uint8))[keep]
    if a.no_color:
        color = np.zeros_like(color)
    normal = oriented_normals(coord)
    sp = superpoints(coord, normal)
    out = Path(a.dst) / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "coord.npy", coord)
    np.save(out / "color.npy", color)
    np.save(out / "normal.npy", normal)
    np.save(out / "superpoint.npy", sp.astype(np.int64))
    np.save(out / "index.npy", keep)
    for k in ("gt_sem", "gt_ins"):
        if k in data:
            np.save(out / f"{k}.npy", data[k][keep])
    sizes = np.bincount(sp)
    print(f"{name}: {len(data['coord'])} -> {len(keep)} points at {a.voxel} m, {sp.max() + 1} superpoints "
          f"(median {int(np.median(sizes))} points), colour {'zeroed' if a.no_color else 'kept'}", flush=True)


if __name__ == "__main__":
    main()
