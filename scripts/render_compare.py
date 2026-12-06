"""Side-by-side pictures of ScanNet++-checkpoint results on one scene: the input scan, the scene's own ground-truth
instances (if it has any), and Volt's semantic and instance output for one or more input variants (for example with
colour and with colour zeroed). All panels share one camera.

Usage: python scripts/render_compare.py --data data/lidarnet/val/cloud_01_room04 \
    --variant "with colour" outputs/ply/lidarnet/color --variant "colour zeroed" outputs/ply/lidarnet/nocolor \
    --out outputs/screenshots/lidarnet/cloud_01_room04.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from export_ply import class_palette, instance_colors, scannetpp_names  # noqa: E402
from render_views import BG, cut, load, overview_cam, panel, render, top_cam  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="scene folder from to_scannetpp.py")
    p.add_argument("--variant", nargs=2, action="append", metavar=("TITLE", "PLY_DIR"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--zcut", type=float, default=1.6)
    p.add_argument("--top", action="store_true", help="also a row of top views")
    p.add_argument("--no-gt", action="store_true", help="leave out gt_ins (e.g. SceneFun3D's labels are not objects)")
    a = p.parse_args()

    d = Path(a.data)
    name = d.name
    xyz = np.load(d / "coord.npy").astype(np.float64)
    rgb = np.load(d / "color.npy")
    m, floor = cut(xyz, a.zcut)
    eye, tgt = overview_cam(xyz[m], floor)
    teye, ttgt, half = top_cam(xyz[m])
    views = [("overview", dict(eye=eye, target=tgt))]
    if a.top:
        views.append(("top", dict(eye=teye, target=ttgt, up=(0, 1, 0), ortho=half)))

    names = scannetpp_names()
    pal = class_palette(len(names))
    for k, v in {"wall": (110, 110, 120), "floor": (80, 80, 80), "ceiling": (140, 140, 140)}.items():
        pal[names.index(k)] = v

    # one row per variant: [a reference panel, Volt classes, Volt instances]; references: input scan, ground truth
    refs = [("input scan" + ("" if rgb.any() else " (no colour)"), rgb, None)]
    if (d / "gt_ins.npy").exists() and not a.no_gt:
        refs.append(("ground-truth instances (dataset labels)", instance_colors(np.load(d / "gt_ins.npy")), None))
    rows, counts = [], np.zeros(len(names), dtype=np.int64)
    for k, (title, ply_dir) in enumerate(a.variant):
        xs, srgb, sem, _ = load(Path(ply_dir) / f"{name}_scannetpp_semantic.ply")
        _, irgb, _, ins = load(Path(ply_dir) / f"{name}_scannetpp_instance.ply")
        assert len(xs) == len(xyz)
        counts += np.bincount(sem[m], minlength=len(names))
        n_inst = len(np.unique(ins[ins >= 0]))
        rows.append([refs[k] if k < len(refs) else None, (f"Volt classes, {title}", srgb, None),
                     (f"Volt instances, {title} ({n_inst})", irgb, ins)])
    top = [c for c in np.argsort(-counts) if counts[c] > 0][:20]
    handles = [mpatches.Patch(color=pal[c] / 255, label=names[c]) for c in top]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for vname, cam in views:
        fig, axes = plt.subplots(len(rows), 3, figsize=(24, 8 * len(rows)), facecolor=np.array(BG) / 255,
                                 squeeze=False)
        for r, row in enumerate(rows):
            for c, cell in enumerate(row):
                if cell is None:
                    axes[r, c].axis("off")
                    continue
                title, col, ins = cell
                px = np.where(ins[m] >= 0, 3, 2) if ins is not None else None
                panel(axes[r, c], render(xyz[m], col[m], px=px, size=(1100, 850), **cam), title)
        fig.legend(handles=handles, loc="lower center", ncol=10, facecolor="black", labelcolor="white",
                   fontsize=12, frameon=False, title="Volt classes (ScanNet++ label set), most frequent",
                   title_fontsize=12)
        fig.suptitle(f"{name}: Volt ScanNet++ checkpoints, zero-shot ({vname})", color="white", fontsize=16)
        path = out.with_name(f"{out.stem}_{vname}{out.suffix}")
        fig.savefig(path, dpi=90, facecolor=np.array(BG) / 255, bbox_inches="tight")
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
