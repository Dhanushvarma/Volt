"""Export coloured PLYs for the visual checks: per scene, one PLY coloured by semantic class and one by instance id.

Each PLY is binary with x, y, z, red, green, blue and integer `label` and `instance` fields, so it can be recoloured in
CloudCompare or MeshLab. Points outside every element or instance keep their scan colour, greyed, so the coloured
parts stand out. label is -1 where there is no class, instance is -1 where there is no instance.

Modes:
  sf3d       SceneFun3D functional elements on the cropped 5 mm scan: ground truth (segment.npy, instance.npy) and
             Volt's prediction, decoded from SceneFun3DTester's benchmark files (run-length masks over raw scan points,
             mapped through crop_mask). Predicted classes come from the instance masks, so semantic clusters under the
             tester's min_points are not shown.
  scannetpp  ScanNet++ classes on the 1 cm scenes from sf3d_to_scannetpp.py: SemSegTester's <scene>_pred.npy and the
             masks in <scene>_insseg.npz from infer_scannetpp_insseg.py (a point takes the best-scoring mask above
             --score-thr).

Usage:
  python scripts/export_ply.py sf3d --scenes 421254 --data data/scenefun3d/val \
      --submit exp/scenefun3d/eval-13view/result/submit --out outputs/ply/scenefun3d
  python scripts/export_ply.py scannetpp --scenes 421254 --data data/sf3d_as_scannetpp/val \
      --sem exp/sf3d_scannetpp/semseg/result --inst exp/sf3d_scannetpp/insseg/result --out outputs/ply/scannetpp
"""

import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

SF3D_NAMES = ["background", "rotate", "key_press", "tip_push", "hook_pull", "pinch_pull", "hook_turn", "foot_push",
              "plug_in", "unplug"]
SF3D_COLORS = np.array([[0, 0, 0], [228, 26, 28], [55, 126, 184], [77, 175, 74], [152, 78, 163], [255, 127, 0],
                        [255, 255, 51], [166, 86, 40], [247, 129, 191], [0, 210, 210]], dtype=np.uint8)


def scannetpp_names():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pointcept.utils.config import Config
    return list(Config.fromfile("weights/scannetpp_joint_base_semseg/config.py").data.names)


def class_palette(n, seed=3):
    """Distinct, fairly bright colours; index i is stable for class i."""
    rng = np.random.default_rng(seed)
    hues = (np.arange(n) * 0.618033988749895) % 1.0
    sat = 0.55 + 0.4 * rng.random(n)
    val = 0.75 + 0.25 * rng.random(n)
    return (hsv_to_rgb(hues, sat, val) * 255).astype(np.uint8)


def hsv_to_rgb(h, s, v):
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    table = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    out = np.zeros((len(h), 3))
    for k, (r, g, b) in enumerate(table):
        m = i == k
        out[m] = np.stack([r[m], g[m], b[m]], 1)
    return out


def instance_colors(ids, seed=7):
    """Random bright colour per instance id, the same id always the same colour."""
    out = np.zeros((len(ids), 3), dtype=np.uint8)
    for k in np.unique(ids[ids >= 0]):
        rng = np.random.default_rng([seed, int(k)])
        out[ids == k] = (hsv_to_rgb(rng.random(1), np.array([0.85]), np.array([1.0]))[0] * 255).astype(np.uint8)
    return out


def grey(color):
    g = (0.3 * color[:, 0] + 0.59 * color[:, 1] + 0.11 * color[:, 2]) * 0.5 + 40
    return np.repeat(g[:, None], 3, 1).clip(0, 255).astype(np.uint8)


def write_ply(path, xyz, rgb, label, instance):
    v = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"),
                                  ("blue", "u1"), ("label", "i4"), ("instance", "i4")])
    v["x"], v["y"], v["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    v["red"], v["green"], v["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    v["label"], v["instance"] = label, instance
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(v, "vertex")], text=False).write(str(path))


def colour_by(labels, palette, base, background=()):
    rgb = grey(base)
    m = (labels >= 0) & ~np.isin(labels, background)
    rgb[m] = palette[labels[m]]
    return rgb


def decode_rle(counts, n):
    runs = np.asarray(counts, dtype=np.int64)
    mask = np.zeros(n, dtype=bool)
    for s, length in zip(runs[0::2], runs[1::2]):
        mask[s - 1:s - 1 + length] = True
    return mask


def sf3d_pred(submit, scene, crop):
    """Per cropped point: predicted class (0 = none) and instance id (-1 = none) from the benchmark files."""
    sem = np.zeros(int(crop.sum()), dtype=np.int32)
    inst = np.full(int(crop.sum()), -1, dtype=np.int32)
    lines = (submit / f"{scene}.txt").read_text().split("\n")
    for k, line in enumerate(l for l in lines if l.strip()):
        rel, cid, _conf = line.split()
        counts = [int(x) for x in (submit / rel).read_text().split()]
        m = decode_rle(counts, len(crop))[crop]
        sem[m], inst[m] = int(cid), k
    return sem, inst


def export_sf3d(a):
    for s in a.scenes:
        d = Path(a.data) / s
        xyz, color = np.load(d / "coord.npy"), np.load(d / "color.npy")
        crop = np.load(d / "crop_mask.npy")
        gt_sem = np.load(d / "segment.npy").astype(np.int32)  # 0 = background, -1 = ignored
        gt_inst = np.load(d / "instance.npy").astype(np.int32)
        pr_sem, pr_inst = sf3d_pred(Path(a.submit), s, crop)
        out = Path(a.out)
        gt_lab = np.where(gt_sem > 0, gt_sem, -1)
        pr_lab = np.where(pr_sem > 0, pr_sem, -1)
        gt_ins = np.where(gt_sem > 0, gt_inst, -1)
        write_ply(out / f"{s}_gt_semantic.ply", xyz, colour_by(gt_lab, SF3D_COLORS, color), gt_lab, gt_ins)
        write_ply(out / f"{s}_gt_instance.ply", xyz,
                  np.where((gt_ins >= 0)[:, None], instance_colors(gt_ins), grey(color)), gt_lab, gt_ins)
        write_ply(out / f"{s}_pred_semantic.ply", xyz, colour_by(pr_lab, SF3D_COLORS, color), pr_lab, pr_inst)
        write_ply(out / f"{s}_pred_instance.ply", xyz,
                  np.where((pr_inst >= 0)[:, None], instance_colors(pr_inst), grey(color)), pr_lab, pr_inst)
        print(f"{s}: {len(xyz)} points, GT {len(np.unique(gt_ins[gt_ins >= 0]))} elements, "
              f"predicted {len(np.unique(pr_inst[pr_inst >= 0]))}", flush=True)


def export_scannetpp(a):
    names = scannetpp_names()
    pal = class_palette(len(names))
    for k in ("wall", "floor", "ceiling"):  # muted, so objects stand out
        if k in names:
            pal[names.index(k)] = {"wall": (110, 110, 120), "floor": (80, 80, 80), "ceiling": (140, 140, 140)}[k]
    for s in a.scenes:
        d = Path(a.data) / s
        xyz, color = np.load(d / "coord.npy"), np.load(d / "color.npy")
        sem = np.load(Path(a.sem) / f"{s}_pred.npy").astype(np.int32)
        sem = sem[:, 0] if sem.ndim == 2 else sem  # SemSegTester saves the top 3 classes for ScanNet++
        assert len(sem) == len(xyz), (len(sem), len(xyz))
        z = np.load(Path(a.inst) / f"{s}_insseg.npz")
        masks = np.unpackbits(z["masks"], axis=1, count=int(z["n_points"])).astype(bool)
        scores, classes = z["scores"], z["classes"]
        inst = np.full(len(xyz), -1, dtype=np.int32)
        inst_cls = np.full(len(xyz), -1, dtype=np.int32)
        order = np.argsort(-scores)
        kept = [i for i in order if scores[i] >= a.score_thr]
        for i in reversed(kept):  # best score written last, so it wins overlaps
            inst[masks[i]], inst_cls[masks[i]] = i, classes[i]
        out = Path(a.out)
        write_ply(out / f"{s}_scannetpp_semantic.ply", xyz, pal[sem], sem, inst)
        write_ply(out / f"{s}_scannetpp_instance.ply", xyz,
                  np.where((inst >= 0)[:, None], instance_colors(inst), grey(color)), inst_cls, inst)
        summary = {names[c]: int((classes[kept] == c).sum()) for c in np.unique(classes[kept])} if kept else {}
        (out / f"{s}_scannetpp_instances.json").write_text(json.dumps(dict(
            score_thr=a.score_thr, kept=len(kept), total=int(len(scores)),
            instances=[dict(id=int(i), cls=names[int(classes[i])], score=round(float(scores[i]), 3),
                            points=int(masks[i].sum())) for i in kept],
            per_class=summary), indent=1))
        print(f"{s}: {len(xyz)} points, {len(kept)}/{len(scores)} instances with score >= {a.score_thr}: "
              f"{dict(sorted(summary.items(), key=lambda x: -x[1])[:12])}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["sf3d", "scannetpp"])
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--submit", help="sf3d: SceneFun3DTester result/submit folder")
    p.add_argument("--sem", help="scannetpp: SemSegTester result folder")
    p.add_argument("--inst", help="scannetpp: infer_scannetpp_insseg.py result folder")
    p.add_argument("--score-thr", type=float, default=0.3)
    a = p.parse_args()
    export_sf3d(a) if a.mode == "sf3d" else export_scannetpp(a)


if __name__ == "__main__":
    main()
