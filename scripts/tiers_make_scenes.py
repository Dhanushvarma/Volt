"""Turn the registered Mid-360 scans (scripts/tiers_register.py) into Volt inputs in the ScanNet++ layout.

Two steps, both in Volt's environment:

  python -I scripts/tiers_make_scenes.py level data/tiers/IndoorOffice2 --yaw-deg -10.6 --floor-range -1.45 -1.15
      levels the map with the IMU's gravity direction, turns it by --yaw-deg about the vertical, puts the floor at
      z = 0, drops points seen only briefly (moving people) and writes level.npz

  python -I scripts/tiers_make_scenes.py scenes data/tiers/IndoorOffice2 --dst data/tiers_scenes/val \
      --crop sw:-3:8:-8.2:-2 --variants map 10s 1s scan
      cuts each crop out of the map (map: all static points; 10s, 1s, scan: the raw scans around the moment the sensor
      was nearest to the crop centre), thins it to 2 cm, estimates normals pointed at the sensor, builds superpoints and
      writes <dst>/<crop>_<variant>/{coord,color,normal,superpoint}.npy with colour set to zero. --add-floor and
      --color-value make the two input checks of the experiment note (synthetic floor, grey instead of black)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from to_scannetpp import superpoints, voxel_first  # noqa: E402


def rot_to_z(up):
    """Rotation that takes the unit vector `up` to +z."""
    v = np.cross(up, [0, 0, 1.0])
    s, c = np.linalg.norm(v), up[2]
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * ((1 - c) / s ** 2)


def level(a):
    d = Path(a.data)
    pts = np.load(d / "points.npy").astype(np.float64)
    sid = np.load(d / "scan_id.npy")
    poses = np.load(d / "poses.npy")
    yaw = np.radians(a.yaw_deg)
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    rot = rz @ rot_to_z(np.load(d / "gravity.npy"))
    pts, pos = pts @ rot.T, poses[:, :3, 3] @ rot.T
    band = (pts[:, 2] > a.floor_range[0]) & (pts[:, 2] < a.floor_range[1])
    zf = float(np.median(pts[band, 2]))
    # the same floor estimate in four quarters of the map, to see tilt or bending
    xs = np.percentile(pts[band, 0], [0, 25, 50, 75, 100])
    quarters = [float(np.median(pts[band & (pts[:, 0] >= lo) & (pts[:, 0] <= hi), 2])) for lo, hi in zip(xs[:-1], xs[1:])]
    pts[:, 2] -= zf
    pos[:, 2] -= zf
    # moving things: a 5 cm cell that was seen only within a short time window is dropped
    keys = np.floor(pts / a.dyn_voxel).astype(np.int64)
    keys -= keys.min(0)
    flat = (keys[:, 0] * (keys[:, 1].max() + 1) + keys[:, 1]) * (keys[:, 2].max() + 1) + keys[:, 2]
    _, inv = np.unique(flat, return_inverse=True)
    first = np.full(inv.max() + 1, 65535, np.int64)
    last = np.zeros(inv.max() + 1, np.int64)
    np.minimum.at(first, inv, sid)
    np.maximum.at(last, inv, sid)
    static = (last - first)[inv] >= a.dyn_scans
    np.savez(d / "level.npz", points=pts.astype(np.float32), scan_id=sid, static=static, sensor=pos.astype(np.float32))
    rep = dict(yaw_deg=a.yaw_deg, floor_z_sensor_frame=zf, floor_points=int(band.sum()), floor_share=float(band.mean()),
               floor_z_quarters=quarters, sensor_height_median=float(np.median(pos[:, 2])), dyn_voxel=a.dyn_voxel,
               dyn_scans=a.dyn_scans, static_share=float(static.mean()), points=int(len(pts)),
               height_percentiles_1_50_99=[float(x) for x in np.percentile(pts[:, 2], [1, 50, 99])])
    (d / "level.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def normals_to_sensor(coord, viewpoint, radius=0.1, max_nn=100):
    import open3d as o3d

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(coord.astype(np.float64)))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
    n = np.asarray(pcd.normals)
    n[np.einsum("ij,ij->i", n, viewpoint - coord) < 0] *= -1  # SLAM knows where each point was seen from
    return n.astype(np.float32)


def scenes(a):
    d = Path(a.data)
    z = np.load(d / "level.npz")
    pts, sid, static, sensor = z["points"], z["scan_id"], z["static"], z["sensor"]
    spans = {"map": None, "10s": 100, "1s": 10, "scan": 1}
    summary = []
    for crop in a.crop:
        name, x0, x1, y0, y1 = crop.split(":")
        x0, x1, y0, y1 = map(float, (x0, x1, y0, y1))
        box = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1) & \
              (pts[:, 2] >= a.zmin) & (pts[:, 2] <= a.zmax)
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        mid = int(np.argmin(np.linalg.norm(sensor[:, :2] - centre, axis=1)))
        for var in a.variants:
            n = spans[var]
            if n is None:
                m = box & static
                used = (0, len(sensor) - 1)
            else:
                lo = max(0, min(mid - n // 2, len(sensor) - n))
                m = box & (sid >= lo) & (sid < lo + n)
                used = (lo, lo + n - 1)
            keep = np.flatnonzero(m)[voxel_first(pts[m], a.voxel)]
            coord, view, scan = pts[keep], sensor[sid[keep]], sid[keep].astype(np.int32)
            if a.add_floor:  # the sensor does not see the floor nearby, but SLAM knows its height
                gx, gy = np.meshgrid(np.arange(x0, x1, a.voxel), np.arange(y0, y1, a.voxel), indexing="ij")
                floor = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], 1).astype(np.float32)
                coord = np.concatenate([coord, floor])
                view = np.concatenate([view, floor + np.float32([0, 0, 1.3])])
                scan = np.concatenate([scan, np.full(len(floor), -1, np.int32)])
            normal = normals_to_sensor(coord, view)
            sp = superpoints(coord, normal)
            out = Path(a.dst) / f"{name}_{var}{a.suffix}"
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "coord.npy", coord.astype(np.float32))
            np.save(out / "color.npy", np.full((len(coord), 3), a.color_value, np.uint8))
            np.save(out / "normal.npy", normal)
            np.save(out / "superpoint.npy", sp.astype(np.int64))
            np.save(out / "scan_id.npy", scan)
            row = dict(scene=out.name, crop=[x0, x1, y0, y1], scans=list(used), sensor_xy=[float(v) for v in sensor[mid, :2]],
                       raw_points=int(m.sum()), points=int(len(coord)), superpoints=int(sp.max() + 1),
                       floor_points=int((coord[:, 2] < 0.1).sum()))
            summary.append(row)
            print(row, flush=True)
    Path(a.dst).mkdir(parents=True, exist_ok=True)
    (Path(a.dst).parent / f"scenes{a.suffix}.json").write_text(json.dumps(summary, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("level")
    q.add_argument("data")
    q.add_argument("--yaw-deg", type=float, default=0.0)
    q.add_argument("--floor-range", type=float, nargs=2, required=True, help="z window (sensor frame, levelled) holding the floor")
    q.add_argument("--dyn-voxel", type=float, default=0.05)
    q.add_argument("--dyn-scans", type=int, default=50, help="a cell must be seen over at least this many scans (10 per second)")
    q = sub.add_parser("scenes")
    q.add_argument("data")
    q.add_argument("--dst", required=True)
    q.add_argument("--crop", nargs="+", required=True, help="name:xmin:xmax:ymin:ymax in the levelled frame")
    q.add_argument("--variants", nargs="+", default=["map", "10s", "1s", "scan"])
    q.add_argument("--voxel", type=float, default=0.02)
    q.add_argument("--zmin", type=float, default=-0.2)
    q.add_argument("--zmax", type=float, default=3.2)
    q.add_argument("--add-floor", action="store_true", help="add a flat floor at z = 0 over the whole crop")
    q.add_argument("--color-value", type=int, default=0, help="value written to all three colour channels (0-255)")
    q.add_argument("--suffix", default="", help="added to the scene names")
    a = p.parse_args()
    level(a) if a.cmd == "level" else scenes(a)


if __name__ == "__main__":
    main()
