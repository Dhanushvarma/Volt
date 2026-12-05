"""Screenshots of the exported PLYs, rendered off-screen by a small numpy point-splat renderer (no display needed).

Views, with the ceiling and upper walls cut at floor + --zcut metres:
  sf3d       per scene: a 2x2 overview (ground truth and prediction, by class and by instance) and close-ups of up to
             --closeups ground-truth functional elements, ground truth next to prediction
  scannetpp  per scene: overview and top view, by ScanNet++ class and by instance, with a legend of the main classes
Coloured points are drawn larger than the greyed scan, so small elements stay visible in the overview.

Usage:
  python scripts/render_views.py sf3d --scenes 421254 --ply outputs/ply/scenefun3d --out outputs/screenshots/scenefun3d
  python scripts/render_views.py scannetpp --scenes 421254 --ply outputs/ply/scannetpp --out outputs/screenshots/scannetpp
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from plyfile import PlyData  # noqa: E402

from export_ply import SF3D_COLORS, SF3D_NAMES  # noqa: E402

BG = (17, 17, 17)


def load(path):
    v = PlyData.read(str(path))["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    rgb = np.stack([v["red"], v["green"], v["blue"]], 1)
    return xyz, rgb, np.asarray(v["label"]), np.asarray(v["instance"])


def render(xyz, rgb, eye, target, up=(0, 0, 1), fov=55.0, size=(1400, 1000), px=None, ortho=None):
    """Z-buffered square splats. px: per-point splat size in pixels. ortho: half-width in metres for a parallel view."""
    W, H = size
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    rel = xyz - eye
    x, y, d = rel @ r, rel @ u, rel @ f
    keep = d > 0.05
    if ortho is None:
        fp = 0.5 * W / np.tan(np.radians(fov) / 2)
        sx, sy = x[keep] / d[keep] * fp + W / 2, -y[keep] / d[keep] * fp + H / 2
    else:
        s = 0.5 * W / ortho
        sx, sy = x[keep] * s + W / 2, -y[keep] * s + H / 2
    d, col = d[keep], rgb[keep]
    px = np.full(keep.sum(), 2) if px is None else px[keep]
    lins, ds, cs = [], [], []
    for p in np.unique(px):
        m = px == p
        bias = 0.03 if p > px.min() else 0.0  # larger (coloured) points win over the surface they sit on
        for dx in range(-(p // 2), p - p // 2):
            for dy in range(-(p // 2), p - p // 2):
                X, Y = np.round(sx[m]).astype(int) + dx, np.round(sy[m]).astype(int) + dy
                ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
                lins.append(Y[ok] * W + X[ok])
                ds.append(d[m][ok] - bias)
                cs.append(col[m][ok])
    lin, dep, col = np.concatenate(lins), np.concatenate(ds), np.concatenate(cs)
    order = np.lexsort((dep, lin))
    first = np.r_[True, lin[order][1:] != lin[order][:-1]]
    sel = order[first]
    img = np.empty((H * W, 3), np.uint8)
    img[:] = BG
    img[lin[sel]] = col[sel]
    return img.reshape(H, W, 3)


def cut(xyz, zcut):
    floor = np.percentile(xyz[:, 2], 1)
    return xyz[:, 2] < floor + zcut, floor


def overview_cam(xyz, floor):
    # frame the room: points seen through doors and windows would otherwise shrink it in the picture
    lo, hi = np.percentile(xyz, 3, axis=0), np.percentile(xyz, 97, axis=0)
    c = (lo + hi) / 2
    c[2] = floor + 0.5
    span = np.linalg.norm((hi - lo)[:2])
    eye = c + np.array([-0.45, -0.75, 0.85]) / np.linalg.norm([-0.45, -0.75, 0.85]) * span * 0.95
    return eye, c


def top_cam(xyz):
    lo, hi = np.percentile(xyz, 1, axis=0), np.percentile(xyz, 99, axis=0)
    c = (lo + hi) / 2
    eye = np.array([c[0], c[1], hi[2] + 5.0])
    return eye, np.array([c[0], c[1], hi[2] - 1.0]), max(hi[0] - lo[0], (hi[1] - lo[1]) * 1.4) / 2 * 1.05


def sizes(label, base=2, big=4):
    return np.where(label >= 0, big, base)


def panel(ax, img, title):
    ax.imshow(img)
    ax.set_title(title, color="white", fontsize=12)
    ax.axis("off")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, facecolor=np.array(BG) / 255, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path, flush=True)


def sf3d(a):
    for s in a.scenes:
        plys = {k: load(Path(a.ply) / f"{s}_{k}.ply") for k in
                ("gt_semantic", "pred_semantic", "gt_instance", "pred_instance")}
        xyz = plys["gt_semantic"][0]
        m, floor = cut(xyz, a.zcut)
        eye, tgt = overview_cam(xyz[m], floor)
        scan_rgb = np.load(Path(a.data) / s / "color.npy") if a.data else None
        fig, axes = plt.subplots(2, 3, figsize=(30, 15), facecolor=np.array(BG) / 255)
        if scan_rgb is not None:
            panel(axes[0, 0], render(xyz[m], scan_rgb[m], eye, tgt), f"{s} laser scan (input: points with colour)")
            teye, ttgt, half = top_cam(xyz[m])
            panel(axes[1, 0], render(xyz[m], scan_rgb[m], teye, ttgt, up=(0, 1, 0), ortho=half), "top view")
        else:
            axes[0, 0].axis("off")
            axes[1, 0].axis("off")
        for ax, k in zip([axes[0, 1], axes[0, 2], axes[1, 1], axes[1, 2]], plys):
            _, rgb, lab, ins = plys[k]
            key = lab if "semantic" in k else ins
            img = render(xyz[m], rgb[m], eye, tgt, px=sizes(key[m], 2, 7))
            n = len(np.unique(ins[(ins >= 0)]))
            who = "ground truth" if k.startswith("gt") else "Volt"
            what = "by class" if "semantic" in k else "by instance"
            panel(ax, img, f"{who}, {what} ({n} elements)")
        present = sorted(set(np.unique(plys["gt_semantic"][2])) | set(np.unique(plys["pred_semantic"][2])) - {-1})
        handles = [mpatches.Patch(color=SF3D_COLORS[c] / 255, label=SF3D_NAMES[c]) for c in present if c > 0]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), facecolor="black", labelcolor="white",
                   fontsize=13, frameon=False)
        save(fig, Path(a.out) / f"{s}_overview.png")

        # close-ups of ground-truth elements: prefer different classes, then the larger ones
        _, _, gl, gi = plys["gt_semantic"]
        ids = [i for i in np.unique(gi) if i >= 0]
        info = sorted(((int(np.bincount(gl[gi == i]).argmax()), -(gi == i).sum(), i) for i in ids))
        chosen, seen = [], set()
        for c, negn, i in info:
            if c not in seen:
                chosen.append(i)
                seen.add(c)
        for c, negn, i in sorted(info, key=lambda t: t[1]):
            if len(chosen) >= a.closeups:
                break
            if i not in chosen:
                chosen.append(i)
        chosen = chosen[: a.closeups]
        if not chosen:
            continue
        fig, axes = plt.subplots(len(chosen), 2, figsize=(16, 7 * len(chosen)), facecolor=np.array(BG) / 255,
                                 squeeze=False)
        room_c = (xyz[m].min(0) + xyz[m].max(0)) / 2
        for row, i in enumerate(chosen):
            ctr = xyz[gi == i].mean(0)
            near = np.linalg.norm(xyz - ctr, axis=1) < a.radius
            to_room = room_c - ctr
            to_room[2] = 0
            to_room = to_room / (np.linalg.norm(to_room) + 1e-9)
            eye = ctr + to_room * a.radius * 1.3 + np.array([0, 0, 0.25])
            cls = SF3D_NAMES[int(np.bincount(gl[gi == i]).argmax())]
            for col, k in enumerate(("gt_semantic", "pred_semantic")):
                _, rgb, lab, _ = plys[k]
                img = render(xyz[near], rgb[near], eye, ctr, fov=45, size=(900, 700), px=sizes(lab[near], 3, 5))
                panel(axes[row, col], img, f"{s}, element {i} ({cls}): " + ("ground truth" if col == 0 else "Volt"))
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), facecolor="black", labelcolor="white",
                   fontsize=13, frameon=False)
        save(fig, Path(a.out) / f"{s}_closeups.png")


def scannetpp(a):
    from export_ply import class_palette, scannetpp_names

    names = scannetpp_names()
    pal = class_palette(len(names))
    for k, v in {"wall": (110, 110, 120), "floor": (80, 80, 80), "ceiling": (140, 140, 140)}.items():
        pal[names.index(k)] = v
    for s in a.scenes:
        xyz, sem_rgb, sem, _ = load(Path(a.ply) / f"{s}_scannetpp_semantic.ply")
        _, ins_rgb, ins_cls, ins = load(Path(a.ply) / f"{s}_scannetpp_instance.ply")
        info = json.loads((Path(a.ply) / f"{s}_scannetpp_instances.json").read_text())
        m, floor = cut(xyz, a.zcut)
        eye, tgt = overview_cam(xyz[m], floor)
        teye, ttgt, half = top_cam(xyz[m])
        fig, axes = plt.subplots(2, 2, figsize=(22, 16), facecolor=np.array(BG) / 255)
        panel(axes[0, 0], render(xyz[m], sem_rgb[m], eye, tgt, px=np.full(m.sum(), 2)), f"{s} ScanNet++ semantic")
        panel(axes[0, 1], render(xyz[m], ins_rgb[m], eye, tgt, px=sizes(ins[m], 2, 3)),
              f"{s} ScanNet++ instances ({info['kept']} with score >= {info['score_thr']})")
        panel(axes[1, 0], render(xyz[m], sem_rgb[m], teye, ttgt, up=(0, 1, 0), px=np.full(m.sum(), 2), ortho=half),
              "top view, semantic")
        panel(axes[1, 1], render(xyz[m], ins_rgb[m], teye, ttgt, up=(0, 1, 0), px=sizes(ins[m], 2, 3), ortho=half),
              "top view, instances")
        counts = np.bincount(sem[m], minlength=len(names))
        top = [c for c in np.argsort(-counts) if counts[c] > 0][:18]
        handles = [mpatches.Patch(color=pal[c] / 255, label=names[c]) for c in top]
        fig.legend(handles=handles, loc="lower center", ncol=9, facecolor="black", labelcolor="white", fontsize=12,
                   frameon=False)
        save(fig, Path(a.out) / f"{s}_scannetpp.png")


def thumbs(a):
    """Top views of the raw scenes, to choose scenes with furniture."""
    n = len(a.scenes)
    cols = 6
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), facecolor=np.array(BG) / 255, squeeze=False)
    for ax, s in zip(axes.flat, a.scenes):
        d = Path(a.ply) / s
        xyz, rgb = np.load(d / "coord.npy").astype(np.float64), np.load(d / "color.npy")
        m, _ = cut(xyz, a.zcut)
        sub = np.flatnonzero(m)[:: max(1, m.sum() // 400_000)]
        eye, tgt, half = top_cam(xyz[sub])
        panel(ax, render(xyz[sub], rgb[sub], eye, tgt, up=(0, 1, 0), size=(500, 500), ortho=half), s)
    for ax in axes.flat[n:]:
        ax.axis("off")
    save(fig, Path(a.out) / "val_thumbnails.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["sf3d", "scannetpp", "thumbs"])
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--ply", required=True, help="PLY folder (thumbs: processed data folder)")
    p.add_argument("--out", required=True)
    p.add_argument("--zcut", type=float, default=1.8)
    p.add_argument("--closeups", type=int, default=3)
    p.add_argument("--radius", type=float, default=0.45)
    p.add_argument("--data", help="sf3d: processed scene folder (for the scan-colour panels)")
    a = p.parse_args()
    {"sf3d": sf3d, "scannetpp": scannetpp, "thumbs": thumbs}[a.mode](a)


if __name__ == "__main__":
    main()
