"""Turn Volt's ScanNet++ instance masks into object poses: one upright box per object, in the frame of the input cloud.

Reads <inst>/<room>_insseg.npz from infer_scannetpp_insseg.py (masks over the input points, scores, classes) and
<data>/<room>/coord.npy from to_scannetpp.py. For each object above the score threshold it prints the box centre,
size, heading of the long side (0-180 degrees, a box has no front) and the height of its most populated 2 cm layer
(the top of a table with an opaque flat top). With --out it also draws a top view with the boxes.

Usage:
  python scripts/object_pose.py --inst exp/lidarnet33/insseg_nocolor/result --data data/lidarnet_nocolor/val \
      --room cloud_01_room04 --out outputs/screenshots/lidarnet33/object_boxes_cloud_01_room04.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
DRAW = ("table", "chair", "office chair", "sofa", "bed", "cabinet", "storage cabinet", "bookshelf")


def class_names():
    sys.path.insert(0, str(ROOT))
    from pointcept.utils.config import Config
    return list(Config.fromfile(str(ROOT / "weights/scannetpp_joint_base_semseg/config.py")).data.names)


def load(inst, data, room):
    z = np.load(Path(inst) / f"{room}_insseg.npz")
    n = int(z["n_points"])
    masks = np.unpackbits(z["masks"], axis=1)[:, :n].astype(bool)
    coord = np.load(Path(data) / room / "coord.npy")
    assert len(coord) == n, (len(coord), n)
    return coord, masks, z["scores"], z["classes"]


def merge_duplicates(masks, scores, iou_thr=0.5):
    """Indices of the masks to keep, best score first. The model scores every (query, class) pair, so one mask can
    come back under two class names; a mask that overlaps a better-scoring kept one by IoU >= iou_thr is dropped."""
    keep = []
    for i in np.argsort(-scores):
        for j in keep:
            inter = np.count_nonzero(masks[i] & masks[j])
            if inter and inter / np.count_nonzero(masks[i] | masks[j]) >= iou_thr:
                break
        else:
            keep.append(i)
    return np.array(keep, dtype=int)


def drop_stray(pts, eps=0.06, min_share=0.05):
    """Keep the connected clusters that hold at least min_share of the mask's points."""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))
    lab = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=5))
    if lab.max() < 0:
        return np.ones(len(pts), bool)
    counts = np.bincount(lab[lab >= 0])
    return np.isin(lab, np.flatnonzero(counts >= min_share * len(pts)))


def box_pose(pts, lo=1.0, hi=99.0):
    """Upright box: heading of the smallest footprint rectangle; percentile extents so stray points don't stretch it."""
    xy, z = pts[:, :2], pts[:, 2]
    best = None
    for a in np.deg2rad(np.arange(0.0, 90.0, 1.0)):
        c, s = np.cos(a), np.sin(a)
        u, v = xy @ np.array([c, s]), xy @ np.array([-s, c])
        u0, u1 = np.percentile(u, [lo, hi])
        v0, v1 = np.percentile(v, [lo, hi])
        if best is None or (u1 - u0) * (v1 - v0) < best[0]:
            best = ((u1 - u0) * (v1 - v0), a, u0, u1, v0, v1)
    _, a, u0, u1, v0, v1 = best
    c, s = np.cos(a), np.sin(a)
    mu, mv = (u0 + u1) / 2, (v0 + v1) / 2
    z0, z1 = np.percentile(z, [lo, hi])
    length, width = u1 - u0, v1 - v0
    yaw = a if length >= width else a + np.pi / 2  # the long side; a rectangle looks the same turned by 180 degrees
    return dict(center=np.array([c * mu - s * mv, s * mu + c * mv, (z0 + z1) / 2]),
                size=np.array([max(length, width), min(length, width), z1 - z0]), yaw=float(np.mod(yaw, np.pi)))


def top_layer(z, bin_m=0.02):
    """Height of the most populated layer of points."""
    h, e = np.histogram(z, bins=np.arange(z.min(), z.max() + 2 * bin_m, bin_m))
    return float((e[h.argmax()] + e[h.argmax() + 1]) / 2)


def objects(coord, masks, scores, classes, names, score_thr, min_points=50):
    out = []
    sel = np.flatnonzero(scores >= score_thr)
    sel = sel[merge_duplicates(masks[sel], scores[sel])]
    for m, s, c in zip(masks[sel], scores[sel], classes[sel]):
        if m.sum() < min_points:
            continue
        pts = coord[m]
        pts = pts[drop_stray(pts)]
        o = box_pose(pts)
        o.update(name=names[int(c)], score=float(s), pts=pts, top=top_layer(pts[:, 2]))
        out.append(o)
    return out


def draw(coord, objs, title, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 9), dpi=110)
    ax.scatter(coord[::7, 0], coord[::7, 1], s=0.15, c="#cfcfcf", linewidths=0)
    colors = [c for i, c in enumerate(plt.get_cmap("tab10").colors) if i != 7]  # skip grey, the background colour
    for k, o in enumerate(o for o in objs if o["name"] in DRAW):
        p = o["pts"][::3]
        ax.scatter(p[:, 0], p[:, 1], s=0.5, color=colors[k % len(colors)], linewidths=0)
        length, width = o["size"][:2]
        c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
        rot = np.array([[c, -s], [s, c]])
        half = np.array([[length, width], [-length, width], [-length, -width], [length, -width], [length, width]]) / 2
        corners = half @ rot.T + o["center"][:2]
        ax.plot(corners[:, 0], corners[:, 1], color="black", lw=1.5)
        ax.plot(*o["center"][:2], "k+", ms=9, mew=1.6)
        top = corners[corners[:, 1].argmax()]  # label above the box so it does not hide the object's points
        ax.annotate(f"{o['name']} {o['score']:.2f}: {length:.2f} x {width:.2f} m, {np.degrees(o['yaw']):.0f}°", top,
                    xytext=(0, 4), textcoords="offset points", fontsize=8, ha="center", va="bottom")
    ax.set_aspect("equal")
    ax.set_xlabel("x in the cloud's frame (m)")
    ax.set_ylabel("y in the cloud's frame (m)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    print("saved", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inst", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--room", required=True)
    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument("--out")
    a = p.parse_args()
    coord, masks, scores, classes = load(a.inst, a.data, a.room)
    objs = objects(coord, masks, scores, classes, class_names(), a.score_thr)
    floor = float(np.percentile(coord[:, 2], 1))
    print(f"{a.room}: {len(coord)} points, floor z = {floor:.2f} m, {len(objs)} objects with score >= {a.score_thr}")
    print(f"{'class':16s} score   centre x, y, z (m)     L x W x H (m)      yaw  fullest layer above floor (m)")
    for o in objs:
        c, sz = o["center"], o["size"]
        print(f"{o['name']:16s} {o['score']:5.2f}  {c[0]:6.2f} {c[1]:6.2f} {c[2]:5.2f}   "
              f"{sz[0]:4.2f} x {sz[1]:4.2f} x {sz[2]:4.2f}  {np.degrees(o['yaw']):4.0f}°  {o['top'] - floor:5.2f}")
    if a.out:
        draw(coord, objs, f"{a.room}: upright boxes from Volt's instance masks, top view", a.out)


if __name__ == "__main__":
    main()
