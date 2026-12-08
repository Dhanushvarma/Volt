"""Pictures for the Mid-360 test (TIERS IndoorOffice2): what went in and what Volt found.

  hall    top view of the levelled map with the sensor path, the test areas and the boxes of the objects found
  area    one area, four panels: input by height, semantic classes, and objects with the colour channels at two values
  spans   one area, four panels: the objects found from the full map, 10 s, 1 s and one scan

The inputs have no colour, so points are shaded by their normal. Scene and result folders follow the commands in
RESULTS.md: fill 0 in data/tiers_scenes and exp/tiers, other fill values in data/tiers_color and exp/tiers_color.

Usage:
  python scripts/tiers_render.py hall --data data/tiers/IndoorOffice2 --fill 128 --out outputs/screenshots/tiers/hall.png
  python scripts/tiers_render.py area --area se --view -0.75 0.25 0.7 --out outputs/screenshots/tiers/area_se.png
  python scripts/tiers_render.py spans --area se --view -0.75 0.25 0.7 --out outputs/screenshots/tiers/spans_se.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from export_ply import class_palette, instance_colors, scannetpp_names  # noqa: E402
from object_pose import box_pose, drop_stray, merge_duplicates  # noqa: E402
from render_views import BG, render  # noqa: E402

SIZE = (1200, 800)
FOV = 55.0
SPANS = {"map": "full map (96 s)", "10s": "10 s", "1s": "1 s", "scan": "one scan (0.1 s)"}


def paths(scene, fill):
    if fill == 0:
        return Path("data/tiers_scenes/val") / scene, Path("exp/tiers")
    return Path("data/tiers_color/val") / f"{scene}_c{fill:03d}", Path("exp/tiers_color")


def load(scene, fill, score_thr=0.3):
    d, e = paths(scene, fill)
    xyz, nrm = np.load(d / "coord.npy").astype(np.float64), np.load(d / "normal.npy").astype(np.float64)
    sem = np.load(e / "semseg/result" / f"{d.name}_pred.npy")
    sem = (sem[:, 0] if sem.ndim == 2 else sem).astype(int)
    z = np.load(e / "insseg/result" / f"{d.name}_insseg.npz")
    objs = []
    if len(z["scores"]):
        masks = np.unpackbits(z["masks"], axis=1, count=int(z["n_points"])).astype(bool)
        sel = np.flatnonzero(z["scores"] >= score_thr)
        sel = sel[merge_duplicates(masks[sel], z["scores"][sel])]
        objs = [(masks[i], float(z["scores"][i]), int(z["classes"][i])) for i in sel]
    return xyz, nrm, sem, objs


class Camera:
    def __init__(self, xyz, view, dist=0.95):
        lo, hi = np.percentile(xyz, 1, axis=0), np.percentile(xyz, 99, axis=0)
        self.target = (lo + hi) / 2
        self.target[2] = 0.6
        v = np.asarray(view, float)
        self.eye = self.target + v / np.linalg.norm(v) * np.linalg.norm((hi - lo)[:2]) * dist

    def shade(self, xyz, nrm, rgb):
        v = self.eye - xyz
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        k = 0.35 + 0.65 * np.abs(np.einsum("ij,ij->i", nrm, v))
        return (np.asarray(rgb, float) * k[:, None]).clip(0, 255).astype(np.uint8)

    def image(self, xyz, rgb, px):
        return render(xyz, rgb, self.eye, self.target, fov=FOV, size=SIZE, px=px)

    def project(self, p):
        f = self.target - self.eye
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1.0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        rel = p - self.eye
        fp = 0.5 * SIZE[0] / np.tan(np.radians(FOV) / 2)
        return rel @ r / (rel @ f) * fp + SIZE[0] / 2, -(rel @ u) / (rel @ f) * fp + SIZE[1] / 2


def panel_objects(ax, cam, xyz, nrm, objs, names, zcut, title):
    keep = xyz[:, 2] < zcut
    inst = np.full(len(xyz), -1)
    for k, (m, _, _) in reversed(list(enumerate(objs))):
        inst[m] = k
    rgb = np.where((inst >= 0)[:, None], instance_colors(inst).astype(float), 150.0)
    ax.imshow(cam.image(xyz[keep], cam.shade(xyz, nrm, rgb)[keep], np.where(inst[keep] >= 0, 3, 2)))
    for m, s, c in objs:
        p = xyz[m]
        sx, sy = cam.project(np.array([[np.median(p[:, 0]), np.median(p[:, 1]), min(np.percentile(p[:, 2], 99), zcut)]]))
        ax.text(float(np.clip(sx[0], 40, SIZE[0] - 40)), float(np.clip(sy[0] - 10, 14, SIZE[1] - 6)), f"{names[c]} {s:.2f}",
                color="white", fontsize=9, ha="center", bbox=dict(facecolor="black", alpha=0.6, lw=0, pad=1.5))
    ax.set_title(title, color="white", fontsize=12)
    ax.axis("off")


def save(fig, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, facecolor=np.array(BG) / 255)
    plt.close(fig)
    print("wrote", out, flush=True)


def area(a):
    names = scannetpp_names()
    scene = f"{a.area}_map"
    xyz, nrm, sem, objs0 = load(scene, 0)
    _, _, _, objs1 = load(scene, a.fill)
    cam = Camera(xyz, a.view)
    keep = xyz[:, 2] < a.zcut
    px = np.full(keep.sum(), 2)
    fig, axes = plt.subplots(2, 2, figsize=(24, 16.6))
    ax = axes[0, 0]
    height = plt.get_cmap("turbo")(np.clip(xyz[:, 2] / a.zcut, 0, 1))[:, :3] * 255
    ax.imshow(cam.image(xyz[keep], cam.shade(xyz, nrm, height)[keep], px))
    ax.set_title(f"Input: {len(xyz):,} points at 2 cm, no colour. Shown by height (blue = floor level, red = {a.zcut:g} m)",
                 color="white", fontsize=12)
    ax.axis("off")
    ax = axes[0, 1]
    pal = class_palette(len(names))
    for k, col in {"wall": (110, 110, 120), "floor": (80, 80, 80), "ceiling": (140, 140, 140)}.items():
        pal[names.index(k)] = col
    ax.imshow(cam.image(xyz[keep], cam.shade(xyz, nrm, pal[sem].astype(float))[keep], px))
    ids, cnt = np.unique(sem[keep], return_counts=True)
    for j, o in enumerate(np.argsort(-cnt)[:12]):
        ax.text(8, 22 + 24 * j, f"{names[ids[o]]} {100 * cnt[o] / keep.sum():.1f}%", color=pal[ids[o]] / 255, fontsize=10,
                bbox=dict(facecolor="black", alpha=0.6, lw=0, pad=1.5))
    ax.set_title("Semantic model: class of every point (share of the points shown)", color="white", fontsize=12)
    ax.axis("off")
    panel_objects(axes[1, 0], cam, xyz, nrm, objs0, names, a.zcut,
                  f"Instance model, colour channels 0 (black): {len(objs0)} objects with score >= 0.3")
    panel_objects(axes[1, 1], cam, xyz, nrm, objs1, names, a.zcut,
                  f"Instance model, colour channels {a.fill} (grey): {len(objs1)} objects with score >= 0.3")
    fig.suptitle(f"Volt on Livox Mid-360 data, zero-shot: TIERS IndoorOffice2, area '{a.area}', all 957 scans registered",
                 color="white", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    save(fig, a.out)


def spans(a):
    names = scannetpp_names()
    ref = load(f"{a.area}_map", a.fill)[0]
    cam = Camera(ref, a.view)
    fig, axes = plt.subplots(2, 2, figsize=(24, 16.6))
    for ax, (var, label) in zip(axes.ravel(), SPANS.items()):
        xyz, nrm, _, objs = load(f"{a.area}_{var}", a.fill)
        panel_objects(ax, cam, xyz, nrm, objs, names, a.zcut,
                      f"{label}: {len(xyz):,} points at 2 cm, {len(objs)} objects with score >= 0.3")
    fig.suptitle(f"Volt on Livox Mid-360 data: how much data it needs. Area '{a.area}', colour channels {a.fill}",
                 color="white", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    save(fig, a.out)


def hall(a):
    names = scannetpp_names()
    z = np.load(Path(a.data) / "level.npz")
    pts, static, sensor = z["points"], z["static"], z["sensor"]
    crops = {r["scene"].split("_")[0]: r["crop"] for r in json.loads(Path("data/tiers_scenes/scenes.json").read_text())}
    m = static & (pts[:, 2] > 0.05) & (pts[:, 2] < 2.5)
    idx = np.flatnonzero(m)[::2]
    idx = idx[np.argsort(pts[idx, 2])]
    fig, ax = plt.subplots(figsize=(20, 10.6), dpi=110)
    sc = ax.scatter(pts[idx, 0], pts[idx, 1], s=0.1, c=pts[idx, 2], cmap="Greys", vmin=-0.8, vmax=2.5, linewidths=0)
    ax.plot(sensor[:, 0], sensor[:, 1], color="#0072B2", lw=1.2, label="sensor path (96 s, 37.5 m)")
    colors = {"table": "#D62728", "chair": "#1B9E4B", "other": "#7B3FA0"}
    count = dict(table=0, chair=0, other=0)
    for name, (x0, x1, y0, y1) in crops.items():
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="#E67E22", lw=1.4, ls="--")
        ax.text(x0 + 0.1, y1 + 0.12, f"area '{name}'", color="#E67E22", fontsize=11, va="bottom")
        xyz, _, _, objs = load(f"{name}_map", a.fill)
        for mask, s, c in objs:
            p = xyz[mask]
            b = box_pose(p[drop_stray(p)])
            kind = "table" if names[c] == "table" else "chair" if "chair" in names[c] else "other"
            count[kind] += 1
            (length, width), co, si = b["size"][:2], np.cos(b["yaw"]), np.sin(b["yaw"])
            half = np.array([[length, width], [-length, width], [-length, -width], [length, -width], [length, width]]) / 2
            corners = half @ np.array([[co, -si], [si, co]]).T + b["center"][:2]
            ax.plot(corners[:, 0], corners[:, 1], color=colors[kind], lw=1.6)
            if kind != "chair":
                ax.text(corners[:, 0].mean(), corners[:, 1].max() + 0.1, f"{names[c]} {s:.2f}", color=colors[kind], fontsize=8,
                        ha="center", va="bottom", bbox=dict(facecolor="white", alpha=0.85, lw=0, pad=1))
    for kind, col in colors.items():
        ax.plot([], [], color=col, lw=1.6, label=f"{kind}: {count[kind]}" if kind != "other" else f"other classes: {count[kind]}")
    ax.set_aspect("equal")
    ax.set_xlim(-7.5, 24.5)
    ax.set_ylim(-9, 6.5)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper left", fontsize=10, framealpha=0.95)
    ax.set_title("TIERS IndoorOffice2, Livox Mid-360 map from KISS-ICP (points 0.05 to 2.5 m above the floor, darker = higher) "
                 f"with the upright boxes of Volt's objects (score >= 0.3, colour channels {a.fill})", fontsize=11)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    plt.close(fig)
    print("wrote", a.out, count, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["hall", "area", "spans"])
    p.add_argument("--out", required=True)
    p.add_argument("--area", help="area and spans: name of the crop (se, sw, nw)")
    p.add_argument("--view", type=float, nargs=3, default=(-0.45, -0.75, 0.85), help="direction from the area to the camera")
    p.add_argument("--fill", type=int, default=128, help="colour fill value of the second run")
    p.add_argument("--zcut", type=float, default=2.2, help="hide points above this height")
    p.add_argument("--data", help="hall: folder with level.npz")
    a = p.parse_args()
    dict(hall=hall, area=area, spans=spans)[a.mode](a)


if __name__ == "__main__":
    main()
