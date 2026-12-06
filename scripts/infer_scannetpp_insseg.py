"""Run Volt's ScanNet++ instance checkpoint on ScanNet++-format scenes, keeping each mask's real score.

InsSegTester writes binarised scores (0 or 1) in its benchmark files, so this reuses its model loading (EMA weights)
and data loader, runs the same forward pass, and saves <save_path>/result/<scene>_insseg.npz: bit-packed masks over
the input points, scores and ScanNet++ class indices, sorted by score.

Usage: python scripts/infer_scannetpp_insseg.py --config-file weights/scannetpp_volt_base_insseg/config.py \
    --options save_path=exp/sf3d_scannetpp/insseg weight=weights/scannetpp_volt_base_insseg/model_best.pth \
    data.test.data_root=data/sf3d_as_scannetpp enable_wandb=False
"""

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pointcept.engines.defaults import (  # noqa: E402
    default_argument_parser,
    default_config_parser,
    default_setup,
)
from pointcept.engines.test import TESTERS  # noqa: E402


def to_numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def main():
    args = default_argument_parser().parse_args()
    cap = float(os.environ.get("MAX_GPU_GIB", 11))  # see run_eval.py: keep headroom after the 2026-12-06 driver fault
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / (torch.cuda.get_device_properties(0).total_memory / 2**30)))
    cfg = default_setup(default_config_parser(args.config_file, args.options))
    tester = TESTERS.build(dict(cfg=cfg, **cfg.test))
    tester.model.eval()
    out_dir = os.path.join(cfg.save_path, "result")
    os.makedirs(out_dir, exist_ok=True)

    stats_path = os.path.join(cfg.save_path, "insseg_stats.json")
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
    ds = tester.test_loader.dataset
    names = [ds.get_data_name(i) for i in range(len(ds))]
    ds.data_list = [p for p, n in zip(ds.data_list, names) if not os.path.exists(os.path.join(out_dir, f"{n}_insseg.npz"))]
    for data_dict in tester.test_loader:
        name = data_dict.pop("name")
        for k, v in data_dict.items():
            if isinstance(v, torch.Tensor):
                data_dict[k] = v.cuda(non_blocking=True)
        torch.cuda.empty_cache()  # the previous scene's cached blocks would count against the cap
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        try:
            with torch.no_grad():
                out = tester.model(data_dict)
            torch.cuda.synchronize()
        except torch.OutOfMemoryError:
            print(name, f"skipped: out of GPU memory (cap {cap} GiB); a rerun retries it", flush=True)
            del data_dict
            torch.cuda.empty_cache()
            continue
        dt = time.time() - t0
        masks = to_numpy(out["pred_masks"]).astype(bool)  # (instances, input points)
        scores = to_numpy(out["pred_scores"]).astype(np.float32)
        classes = to_numpy(out["pred_classes"]).astype(np.int32)
        assert masks.shape[1] == data_dict["origin_coord"].shape[0], (masks.shape, data_dict["origin_coord"].shape)
        del out, data_dict
        np.savez_compressed(
            os.path.join(out_dir, f"{name}_insseg.npz"),
            masks=np.packbits(masks, axis=1),
            n_points=masks.shape[1],
            scores=scores,
            classes=classes,
        )
        stats[name] = dict(
            seconds=round(dt, 2),
            peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            points=int(masks.shape[1]),
            instances=int(len(scores)),
            instances_score_ge_0_3=int((scores >= 0.3).sum()),
            instances_score_ge_0_5=int((scores >= 0.5).sum()),
        )
        print(name, stats[name], flush=True)
        with open(stats_path, "w") as f:  # after each scene, so a rerun keeps earlier scenes' stats
            json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
