"""One picture of many scenes: Volt's objects (instance PLYs from export_ply.py scannetpp) over the greyed scan, one
tile per scene, titled with the number of objects and their most common classes.

Usage: python scripts/render_sheet.py --ply outputs/ply/lidarnet33/nocolor --title "colour zeroed" \
    --out outputs/screenshots/lidarnet33/sheet_nocolor.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from render_views import BG, cut, load, overview_cam, render  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ply", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="")
    p.add_argument("--cols", type=int, default=6)
    p.add_argument("--zcut", type=float, default=1.6)
    a = p.parse_args()

    files = sorted(Path(a.ply).glob("*_scannetpp_instance.ply"))
    rows = (len(files) + a.cols - 1) // a.cols
    fig, axes = plt.subplots(rows, a.cols, figsize=(4.6 * a.cols, 4.2 * rows), facecolor=np.array(BG) / 255,
                             squeeze=False)
    for ax, f in zip(axes.flat, files):
        name = f.name.replace("_scannetpp_instance.ply", "")
        xyz, rgb, _, ins = load(f)
        info = json.loads((f.parent / f"{name}_scannetpp_instances.json").read_text())
        m, floor = cut(xyz, a.zcut)
        eye, tgt = overview_cam(xyz[m], floor)
        ax.imshow(render(xyz[m], rgb[m], eye, tgt, size=(700, 560), px=np.where(ins[m] >= 0, 3, 2)))
        top = sorted(info["per_class"].items(), key=lambda kv: -kv[1])[:3]
        ax.set_title(f"{name.replace('cloud_', '')}: {info['kept']} objects\n" + ", ".join(f"{k} {v}" for k, v in top),
                     color="white", fontsize=10)
        ax.axis("off")
    for ax in axes.flat[len(files):]:
        ax.axis("off")
    fig.suptitle(f"Volt ScanNet++ instances, zero-shot, {a.title} (score >= 0.3; grey = scan)", color="white",
                 fontsize=16)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=80, facecolor=np.array(BG) / 255, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
