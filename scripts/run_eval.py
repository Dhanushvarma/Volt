"""Run Volt's tester like tools/test.py, in this process, with timing, peak GPU memory and a RAM guard.

Takes the same arguments as tools/test.py (single GPU). Writes <save_path>/eval_stats.json next to the tester's
test.log: wall time, seconds per scene (the tester's own timer), torch peak allocated/reserved memory, the process's
peak in nvidia-smi, and the final metrics parsed from test.log. gpu_samples.csv logs GPU memory, temperature, SM clock,
power and the machine's available RAM every second.

For SceneFun3D configs it swaps in two equivalents of the upstream classes (same views, fragments and math):
  SceneFun3DDatasetLazy        builds the test fragments one view at a time. Upstream builds all 13 views x ~17
                               fragments of a scene up front, which took tens of GB of RAM and on 2026-12-05 led
                               systemd-oomd to kill the desktop session.
  ResumableSceneFun3DTester    saves each scene's prediction to result/scenes/<scene>.npz and skips saved scenes on a
                               rerun; metrics are computed over all saved scenes with the tester's own functions.
Safeguards (added 2026-12-06 after an NVIDIA driver fault hung a run that held 12.2 GB of the 16 GB GPU):
  MAX_GPU_GIB (11)      per-process cap on PyTorch's GPU memory; a scene that needs more raises out-of-memory
  out-of-memory         the scene is logged to result/failed/ and skipped; a rerun retries it
  PARTIAL_METRICS (0)   1: compute metrics over the saved scenes even if some are missing (logged as PARTIAL)
  STALL_MIN (20)        stop the run if test.log has not changed for this many minutes (a hang)
  MIN_AVAIL_GIB (16)    stop the run if the machine's available RAM falls below this
  METRICS_SCENES        comma-separated scene names: run and score only these (to compare variants on one set)
"""

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from copy import deepcopy
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # same as PYTHONPATH=./ in scripts/test.sh

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from pointcept.datasets import collate_fn  # noqa: E402
from pointcept.datasets.builder import DATASETS  # noqa: E402
from pointcept.datasets.scenefun3d import SceneFun3DDataset  # noqa: E402
from pointcept.engines.defaults import (  # noqa: E402
    AMP_DTYPE,
    default_argument_parser,
    default_config_parser,
    default_setup,
)
from pointcept.engines.test import TESTERS, SceneFun3DTester  # noqa: E402
from pointcept.utils.logger import get_root_logger  # noqa: E402
from pointcept.utils.misc import AverageMeter, intersection_and_union, make_dirs  # noqa: E402


def cgroup_file(name):
    """This process's cgroup v2 memory file (the whole job when it runs as a systemd unit)."""
    rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
    return Path("/sys/fs/cgroup" + rel) / name


def read_gib(path):
    try:
        return int(path.read_text().split()[0]) / 2**30
    except Exception:
        return float("nan")


def mem_available_gib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return float("inf")


class GpuSampler(threading.Thread):
    """Samples nvidia-smi and /proc/meminfo every second until stopped (bounded: about 28 h). Logs to a CSV; stops
    the run with SIGTERM if available RAM drops below min_avail_gib, to protect the desktop session."""

    def __init__(self, csv_path, min_avail_gib, log_path=None, stall_min=20.0, period=1.0, max_iters=100_000):
        super().__init__(daemon=True)
        self.csv_path, self.min_avail, self.period, self.max_iters = csv_path, min_avail_gib, period, max_iters
        self.log_path, self.stall_s = log_path, stall_min * 60
        self.peak_mib = 0
        self.max_temp = 0
        self.min_avail_seen = float("inf")
        self.stop_event = threading.Event()

    @staticmethod
    def query(args):
        cmd = ["nvidia-smi", args, "--format=csv,noheader,nounits"]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout

    def run(self):
        pid = str(os.getpid())
        t0 = time.time()
        with open(self.csv_path, "a") as f:
            f.write("seconds,process_mib,temperature_c,sm_clock_mhz,power_w,ram_available_gib,job_ram_gib\n")
            for _ in range(self.max_iters):
                if self.stop_event.wait(self.period):
                    break
                avail = mem_available_gib()
                self.min_avail_seen = min(self.min_avail_seen, avail)
                if avail < self.min_avail:
                    get_root_logger().error(f"RAM guard: {avail:.1f} GiB available < {self.min_avail} GiB, stopping")
                    f.write(f"# RAM guard stop at {avail:.1f} GiB available\n")
                    f.flush()
                    os.kill(os.getpid(), signal.SIGTERM)
                    return
                if self.log_path and os.path.exists(self.log_path):
                    idle = time.time() - os.path.getmtime(self.log_path)
                    if idle > self.stall_s:
                        get_root_logger().error(f"Watchdog: no progress for {idle / 60:.0f} min, stopping")
                        f.write(f"# watchdog stop after {idle / 60:.0f} min without progress\n")
                        f.flush()
                        os.kill(os.getpid(), signal.SIGTERM)
                        return
                try:
                    apps = self.query("--query-compute-apps=pid,used_memory")
                    gpu = [s.strip() for s in self.query("--query-gpu=temperature.gpu,clocks.sm,power.draw").split(",")]
                except Exception:
                    continue
                mib = 0
                for line in apps.splitlines():
                    parts = [s.strip() for s in line.split(",")]
                    if len(parts) == 2 and parts[0] == pid and parts[1].isdigit():
                        mib = int(parts[1])
                self.peak_mib = max(self.peak_mib, mib)
                if gpu and gpu[0].isdigit():
                    self.max_temp = max(self.max_temp, int(gpu[0]))
                job = read_gib(cgroup_file("memory.current"))
                f.write(f"{time.time() - t0:.0f},{mib}," + ",".join(gpu) + f",{avail:.1f},{job:.2f}\n")
                f.flush()


class LazyFragments:
    """The test fragments of all views of one scene, built one view at a time when the tester slices them."""

    def __init__(self, base, augs, voxelize, crop, post):
        self.base, self.augs, self.voxelize, self.crop, self.post = base, augs, voxelize, crop, post
        counts = [len(self._parts(a, light=True)) for a in range(len(augs))]
        self.starts = np.cumsum([0] + counts)
        self.cur, self.cur_parts = None, None

    def _parts(self, a, light=False):
        data = deepcopy({"coord": self.base["coord"]} if light else self.base)  # light: only to count fragments
        data = self.augs[a](data)
        if self.voxelize is not None:
            parts = self.voxelize(data)
        else:
            data["index"] = np.arange(data["coord"].shape[0])
            parts = [data]
        out = []
        for p in parts:
            out += self.crop(p) if self.crop is not None else [p]
        return out

    def __len__(self):
        return int(self.starts[-1])

    def __getitem__(self, key):
        assert isinstance(key, slice)
        out = []
        for i in range(*key.indices(len(self))):
            a = int(np.searchsorted(self.starts, i, side="right") - 1)
            if a != self.cur:
                self.cur, self.cur_parts = a, None  # free the previous view first
                self.cur_parts = self._parts(a)
            out.append(self.post(self.cur_parts[i - self.starts[a]]))
        return out


@DATASETS.register_module()
class SceneFun3DDatasetLazy(SceneFun3DDataset):
    def prepare_test_data(self, idx):  # mirrors SceneFun3DDataset.prepare_test_data
        data_dict = self.transform(self.get_data(idx))
        result = dict(
            segment=data_dict.pop("segment"),
            name=data_dict.pop("name"),
            origin_coord=data_dict.pop("origin_coord"),
            crop_mask=data_dict.pop("crop_mask"),
            instance=data_dict.pop("instance"),
        )
        result["fragment_list"] = LazyFragments(
            data_dict, self.aug_transform, self.test_voxelize, self.test_crop, self.post_transform
        )
        return result


@TESTERS.register_module()
class ResumableSceneFun3DTester(SceneFun3DTester):
    """SceneFun3DTester.test (pointcept/engines/test.py) with each scene saved, so an interrupted run resumes."""

    def test(self):
        assert self.test_loader.batch_size == 1
        logger = get_root_logger()
        cfg = self.cfg
        result = Path(cfg.save_path) / "result"
        scene_dir, save_dir = result / "scenes", result / "submit"
        mask_dir = save_dir / "predicted_masks"
        make_dirs(scene_dir)
        make_dirs(mask_dir)
        ds = self.test_loader.dataset
        all_names = [ds.get_data_name(i) for i in range(len(ds))]
        only = os.environ.get("METRICS_SCENES")  # comma-separated: restrict the run and its metrics to these scenes
        if only:
            keep = set(only.split(","))
            ds.data_list = [p for p, n in zip(ds.data_list, all_names) if n in keep]
            all_names = [n for n in all_names if n in keep]
        done = {p.stem for p in scene_dir.glob("*.npz")}
        ds.data_list = [p for p, n in zip(ds.data_list, all_names) if n not in done]
        logger.info(f">>>>>>>>>>>>>>>> Start Evaluation: {len(done)} scenes saved before, {len(ds)} to run")

        batch_time, inter_m, union_m, target_m = AverageMeter(), AverageMeter(), AverageMeter(), AverageMeter()
        self.model.eval()
        for idx, data_dict in enumerate(self.test_loader):
            start = time.time()
            data_dict = data_dict[0]
            fragment_list = data_dict.pop("fragment_list")
            segment = data_dict.pop("segment")
            data_dict.pop("instance")
            data_name = data_dict.pop("name")
            pred_probs = torch.zeros((segment.size, cfg.data.num_classes)).cuda()
            pred_votes = torch.zeros((segment.size)).cuda()
            n_frag = len(fragment_list)
            try:
                self._fragments(fragment_list, n_frag, pred_probs, pred_votes, idx, data_name, logger)
            except torch.OutOfMemoryError as e:
                cap = os.environ.get("MAX_GPU_GIB", "11")
                logger.error(f"Out of GPU memory on {data_name} (cap {cap} GiB): skipped; a rerun retries it")
                make_dirs(result / "failed")
                (result / "failed" / f"{data_name}.txt").write_text(str(e)[:4000])
                del fragment_list, pred_probs, pred_votes
                torch.cuda.empty_cache()
                continue
            pred = pred_probs.max(1)[1].data.cpu().numpy()

            # instance clustering and benchmark files, as upstream
            crop_mask = data_dict.pop("crop_mask")
            origin_coord = data_dict.pop("origin_coord")
            n_raw, n_point = crop_mask.shape[0], pred.shape[0]
            lines, classes, scores, ids = [], [], [], []
            instance_id = 0
            for cid in range(1, cfg.data.num_classes):
                point_ids = np.flatnonzero(pred == cid)
                if point_ids.size < cfg.min_points:
                    continue
                k = min(cfg.knn + 1, point_ids.size)
                distances, neighbors = cKDTree(origin_coord[point_ids]).query(origin_coord[point_ids], k=k)
                rows = np.repeat(np.arange(point_ids.size), k)
                cols = neighbors.reshape(-1)
                valid = (rows != cols) & (distances.reshape(-1) <= cfg.knn_radius)
                graph = coo_matrix(
                    (np.ones(valid.sum(), dtype=np.uint8), (rows[valid], cols[valid])),
                    shape=(point_ids.size, point_ids.size),
                )
                _, labels = connected_components(graph, directed=False)
                for component_id in range(labels.max() + 1):
                    vids = point_ids[labels == component_id]
                    if vids.size < cfg.min_points:
                        continue
                    raw_mask = np.zeros(n_raw, dtype=np.uint8)
                    raw_mask[np.flatnonzero(crop_mask)[vids]] = 1
                    name = f"{data_name}_{instance_id:03d}.txt"
                    m = np.concatenate(([0], raw_mask, [0]))
                    runs = np.flatnonzero(m[1:] != m[:-1]) + 1
                    runs[1::2] -= runs[::2]
                    (mask_dir / name).write_text(" ".join(map(str, runs)))
                    confidence = float(pred_probs[vids, cid].mean())
                    lines.append(f"predicted_masks/{name} {cid} {confidence:.4f}")
                    instance_id += 1
                    classes.append(cid)
                    scores.append(confidence)
                    ids.append(vids.astype(np.int32))
            (save_dir / f"{data_name}.txt").write_text("\n".join(lines))
            np.savez(
                scene_dir / f"{data_name}.npz",
                pred=pred.astype(np.int8),
                classes=np.array(classes, dtype=np.int64),
                scores=np.array(scores, dtype=np.float64),
                offsets=np.cumsum([0] + [len(v) for v in ids]),
                point_ids=np.concatenate(ids) if ids else np.zeros(0, np.int32),
                fragments=n_frag,
                seconds=time.time() - start,
            )

            intersection, union, target = intersection_and_union(
                pred, segment, cfg.data.num_classes, cfg.data.ignore_index
            )
            inter_m.update(intersection)
            union_m.update(union)
            target_m.update(target)
            mask = union != 0
            iou = np.mean((intersection / (union + 1e-10))[mask])
            acc = sum(intersection) / (sum(target) + 1e-10)
            m_iou = np.mean(inter_m.sum / (union_m.sum + 1e-10))
            m_acc = np.mean(inter_m.sum / (target_m.sum + 1e-10))
            batch_time.update(time.time() - start)
            logger.info(
                f"Test: {data_name} [{idx + 1}/{len(self.test_loader)}]-{segment.size} "
                f"Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                f"Accuracy {acc:.4f} ({m_acc:.4f}) mIoU {iou:.4f} ({m_iou:.4f})"
            )
            del fragment_list, pred_probs, pred_votes

        names = sorted(p.stem for p in scene_dir.glob("*.npz") if p.stem in set(all_names))
        missing = sorted(set(all_names) - set(names))
        if missing:
            logger.info(f"{len(names)}/{len(all_names)} scenes saved; missing: {' '.join(missing)}")
            if os.environ.get("PARTIAL_METRICS") != "1":
                return
            if not names:
                return
            logger.info(f"PARTIAL metrics over {len(names)} of {len(all_names)} scenes follow")
        self.final_metrics(scene_dir, names)

    def _fragments(self, fragment_list, n_frag, pred_probs, pred_votes, idx, data_name, logger):
        """The upstream fragment loop: softmax of each fragment added to the per-point sums (pred_probs, in place)."""
        cfg = self.cfg
        for i in range(n_frag):
            input_dict = collate_fn(fragment_list[i : i + 1])
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            idx_part = input_dict["index"]
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=cfg.enable_amp, dtype=AMP_DTYPE[cfg.amp_dtype]):
                    pred_part = self.model(input_dict)["seg_logits"]
                pred_part = F.softmax(pred_part, -1)
                if cfg.empty_cache:
                    torch.cuda.empty_cache()
                bs = 0
                for be in input_dict["offset"]:
                    pred_probs[idx_part[bs:be], :] += pred_part[bs:be]
                    pred_votes[idx_part[bs:be]] += 1
                    bs = be
            if i % 10 == 0 or i == n_frag - 1:
                logger.info(f"Test: {idx + 1}/{len(self.test_loader)}-{data_name}, Batch: {i}/{n_frag}")
        pred_probs /= pred_votes.unsqueeze(-1)

    def final_metrics(self, scene_dir, names):
        """Metrics over all saved scenes, with the tester's own associate_instances and evaluate_matches."""
        logger = get_root_logger()
        cfg = self.cfg
        root = Path(cfg.data.test.data_root) / cfg.data.test.split
        record = {}
        for n, name in enumerate(names):
            if n % 5 == 0:
                logger.info(f"Metrics: scene {n + 1}/{len(names)}")  # keeps the stall watchdog quiet
            z = np.load(scene_dir / f"{name}.npz")
            segment = np.load(root / name / "segment.npy").reshape(-1).astype(np.int32)
            instance = np.load(root / name / "instance.npy").reshape(-1).astype(np.int32)
            pred = z["pred"].astype(np.int64)
            off, pid = z["offsets"], z["point_ids"]
            masks = np.zeros((len(z["classes"]), len(pred)), dtype=np.uint8)
            for k in range(len(z["classes"])):
                masks[k, pid[off[k] : off[k + 1]]] = 1
            gt, pr = self.associate_instances(
                dict(pred_classes=z["classes"], pred_scores=z["scores"], pred_masks=masks), segment, instance
            )
            for lst in list(pr.values()) + [g["matched_pred"] for v in gt.values() for g in v]:
                for p in lst:
                    p.pop("mask", None)  # evaluate_matches needs counts only; the masks would cost GBs
            intersection, union, target = intersection_and_union(
                pred, segment, cfg.data.num_classes, cfg.data.ignore_index
            )
            record[name] = dict(intersection=intersection, union=union, target=target, gt=gt, pred=pr)

        ap_scores = self.evaluate_matches(list(record.values()))
        logger.info(
            "Val result: mAP/AP50/AP25 {:.4f}/{:.4f}/{:.4f}.".format(
                ap_scores["all_ap"], ap_scores["all_ap_50%"], ap_scores["all_ap_25%"]
            )
        )
        for i, label_name in enumerate(self.valid_class_names):
            c = ap_scores["classes"][label_name]
            logger.info(
                f"Class_{i}-{label_name} Result: AP/AP50/AP25 {c['ap']:.4f}/{c['ap50%']:.4f}/{c['ap25%']:.4f}"
            )
        intersection = np.sum([r["intersection"] for r in record.values()], axis=0)
        union = np.sum([r["union"] for r in record.values()], axis=0)
        target = np.sum([r["target"] for r in record.values()], axis=0)
        iou_class = intersection / (union + 1e-10)
        acc_class = intersection / (target + 1e-10)
        logger.info(
            "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}".format(
                np.mean(iou_class), np.mean(acc_class), sum(intersection) / (sum(target) + 1e-10)
            )
        )
        for i in range(cfg.data.num_classes):
            logger.info(
                f"Class_{i} - {cfg.data.names[i]} Result: iou/accuracy {iou_class[i]:.4f}/{acc_class[i]:.4f}"
            )
        logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")


NUM = r"(\d+\.\d+|nan)"  # the AP line ends with a full stop, so match whole decimals only
SCENE_RE = re.compile(r"Test: (\S+) \[(\d+)/(\d+)\]-(\d+) Batch ([\d.]+) \(([\d.]+)\)")
FRAG_RE = re.compile(r"Test: \d+/\d+-(\S+), Batch: (\d+)/(\d+)")
AP_RE = re.compile(rf"Val result: mAP/AP50/AP25 {NUM}/{NUM}/{NUM}")
IOU_RE = re.compile(rf"Val result: mIoU/mAcc/allAcc {NUM}/{NUM}/{NUM}")
CLS_AP_RE = re.compile(rf"Class_\d+-(\S+) Result: AP/AP50/AP25 {NUM}/{NUM}/{NUM}")
CLS_IOU_RE = re.compile(rf"Class_\d+ - (\S+) Result: iou/accuracy {NUM}/{NUM}")


def parse_log(path):
    scenes, frags, res = {}, {}, {}
    with open(path) as f:
        for line in f:
            if m := SCENE_RE.search(line):
                scenes[m[1]] = dict(points=int(m[4]), seconds=float(m[5]))
            elif m := FRAG_RE.search(line):
                frags[m[1]] = int(m[3])
            elif m := AP_RE.search(line):
                res.update(mAP=float(m[1]), AP50=float(m[2]), AP25=float(m[3]))
            elif m := IOU_RE.search(line):
                res.update(mIoU=float(m[1]), mAcc=float(m[2]), allAcc=float(m[3]))
            elif m := CLS_AP_RE.search(line):
                res.setdefault("class_ap", {})[m[1]] = dict(AP=float(m[2]), AP50=float(m[3]), AP25=float(m[4]))
            elif m := CLS_IOU_RE.search(line):
                res.setdefault("class_iou", {})[m[1]] = float(m[2])
    for name, n in frags.items():
        if name in scenes:
            scenes[name]["fragments"] = n
    return scenes, res


def main():
    args = default_argument_parser().parse_args()
    assert args.num_gpus in (None, 1) and args.num_machines == 1, "single GPU only"
    cfg = default_config_parser(args.config_file, args.options)
    if cfg.test.type == "SceneFun3DTester":
        cfg.test.type = "ResumableSceneFun3DTester"
        cfg.data.test.type = "SceneFun3DDatasetLazy"
    os.makedirs(cfg.save_path, exist_ok=True)

    cap = float(os.environ.get("MAX_GPU_GIB", 11))
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total))
    sampler = GpuSampler(
        os.path.join(cfg.save_path, "gpu_samples.csv"),
        float(os.environ.get("MIN_AVAIL_GIB", 16)),
        log_path=os.path.join(cfg.save_path, "test.log"),
        stall_min=float(os.environ.get("STALL_MIN", 20)),
    )
    sampler.start()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    cfg = default_setup(cfg)
    tester = TESTERS.build(dict(cfg=cfg, **cfg.test))
    t_build = time.time() - t0
    tester.test()
    wall = time.time() - t0
    sampler.stop_event.set()
    sampler.join(timeout=10)

    scenes, results = parse_log(os.path.join(cfg.save_path, "test.log"))
    secs = sorted(s["seconds"] for s in scenes.values())
    stats = dict(
        config=args.config_file,
        options=args.options,
        weight=cfg.weight,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        wall_seconds=round(wall, 1),
        build_seconds=round(t_build, 1),
        num_scenes_this_run=len(scenes),
        seconds_per_scene_mean=round(sum(secs) / len(secs), 2) if secs else None,
        seconds_per_scene_median=secs[len(secs) // 2] if secs else None,
        seconds_per_scene_max=secs[-1] if secs else None,
        torch_peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        torch_peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2),
        nvidia_smi_peak_gib=round(sampler.peak_mib / 1024, 2),
        gpu_max_temperature_c=sampler.max_temp,
        gpu_cap_gib=cap,
        ram_min_available_gib=round(sampler.min_avail_seen, 1),
        job_ram_peak_gib=round(read_gib(cgroup_file("memory.peak")), 2),
        results=results,
        scenes=scenes,
    )
    out = os.path.join(cfg.save_path, "eval_stats.json")
    if os.path.exists(out):  # a resumed run: keep earlier runs' stats too
        os.replace(out, out.replace(".json", f".before-{int(time.time())}.json"))
    with open(out, "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("scenes", "results")}, indent=1))
    print({k: v for k, v in results.items() if not k.startswith("class_")})
    print("stats:", out)


if __name__ == "__main__":
    main()
