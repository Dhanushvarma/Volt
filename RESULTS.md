# Volt on SceneFun3D val: evaluation results

Evaluation of the released Volt checkpoints (ECCV 2026) on Dhanush's desktop, started 2026-12-05. Evaluation only;
data is SceneFun3D val only, since ScanNet++ data is pending access approval. Work branch `scenefun3d-eval` of the fork
`Dhanushvarma/Volt`, from upstream `8dcd608`. SceneFun3D is licensed for non-commercial research use only: no data,
PLYs or screenshots are in this repo (they are in `outputs/`, which git ignores).

State on 2026-12-06 01:05 JST: in progress. 7 of 30 scenes evaluated with the 13-view protocol; GPU work paused after
an NVIDIA driver fault (issue 11) until Dhanush decides how to continue.

## Machine (checked 2026-12-05)

| Item | Value |
|---|---|
| GPU | NVIDIA RTX A5000 Laptop GPU, 16 GB. The desktop uses 0.4-4 GB |
| Driver | 595.99.02 (open kernel module), CUDA 13.2 capable |
| CUDA toolkit used for the build | System `nvidia-cuda-toolkit` 12.4 (`/usr/bin/nvcc`) with gcc-13. The README asks for CUDA 12.6 |
| CPU, RAM | i9-11950H (16 threads), 123 GiB |
| Python env | uv, from `pyproject.toml`: torch 2.8.0+cu126, flash-attn 2.8.3, spconv-cu126 2.3.8, open3d 0.19.0 |

## Results so far

### Step 4: released SceneFun3D checkpoint on val (13 views)

Not complete: 7 of 30 scenes. The per-scene results agree with the released `train.log`, which lists the 4 scenes its
rank-0 GPU tested:

| Scene | Points | Fragments | mIoU here | mIoU in the released log | Seconds here | Seconds in the log |
|---|---|---|---|---|---|---|
| 466876 (smoke test) | 2,787,715 | 221 | 0.2880 | 0.2894 | 355-445 | 29.1 |
| 422356 | 4,185,789 | | 0.5484 | 0.5494 | 784 | 55.8 |

The point counts of all 4 logged scenes match the released log exactly, so the preprocessing and crop are the same.
The smoke-test scene also gives the same 221 forward passes. Full-set AP50 (released: 53.65) is not measured yet.

### Step 7 preview: ScanNet++ checkpoints, zero-shot on a real LiDAR scan (LiDAR-Net)

A quick test Dhanush asked for on 2026-12-06: one room of LiDAR-Net (`~/Downloads/living/cloud_01_room04.ply`,
11.4 M points with colour and the dataset's own `sem`/`ins` labels), thinned to one point per 2 cm (429,188 points).
Pictures: `outputs/screenshots/lidarnet/cloud_01_room04_{overview,top}.png`.

| Input | Confident objects (score >= 0.3) | Classes of those objects |
|---|---|---|
| With the scan's colour | 21 of 341 masks | chair 6, window 5, table 3, pillow 3, plant 2, sofa 1, plant pot 1 |
| Colour zeroed | 14 of 344 masks | chair 4, window 4, table 2, pillow 2, cabinet 1, sofa 1 |

- Found and separated in both variants: the sofa (scores 0.87 / 0.82 with / without colour), the armchair, two small
  chairs, the desk and its chair, the round side table and the sofa cushions.
- Without colour the semantic labels hardly change, but the plant is no longer a confident object (the instance model
  calls it a cabinet, 0.44), and a low-score false "window" on a plain wall (0.35, 28,558 points) disappears.
- The sofa is one object where LiDAR-Net splits it into 2-3 sections. The window wall gets window, curtain and blind
  labels.
- Speed on this room: instance model 1.3 s and 2.9 GB peak GPU memory; semantic model 35 s with 13 views.
- Not measured: LiDAR-Net uses its own class list, so numbers would need a class mapping.

### All 33 LiDAR-Net "living" rooms, zero-shot, 1 view (2026-12-06)

The same two checkpoints on every room in `~/Downloads/living` (rooms and corridors, 1.5-12 M points each, thinned to
2 cm: 65-429 k points). There was one test view (as a robot would run it), with the scan's colour and with colour
zeroed. Pictures:
- all rooms, colour zeroed: `outputs/screenshots/lidarnet33/sheet_nocolor.png`;
- three rooms in detail: `outputs/screenshots/lidarnet33/<room>_overview.png`.

| | With colour | Colour zeroed |
|---|---|---|
| Confident objects (score >= 0.3), all rooms | 379 | 291 (-23%) |
| Most common classes | pillow 87, window 47, table 37, chair 29, cabinet 28, door 23, ceiling lamp 20 | pillow 81, window 43, table 29, chair 25, door 24, cabinet 19, ceiling lamp 10 |

| Speed per room on this laptop GPU (1 view, 2 cm, colour zeroed) | Mean | Max |
|---|---|---|
| Semantic model | 1.0 s | 3.1 s |
| Instance model | 0.38 s | 1.13 s |
| Peak GPU memory (instance model) | | 3.1 GiB |

What the pictures show:
- **Bedrooms:** each bed is one object and its pillows separate objects, so most of the pillow count is real.
- **Living and dining rooms:** tables, chairs, sofas and desks separate.
- **Kitchens:** cabinet and counter blocks, a sink and a kettle.
- **Bathrooms:** toilet, sink, cabinet.
- **Corridors:** only doors and windows.
- **Without colour:** small items drop out first, such as plants, lamps and a bottle. Large furniture stays.
- **Errors:**
  - long rail-like structures are called "window";
  - in sparse scans, cabinets come out as rough blocks;
  - a sectional sofa is one object.

The LiDAR-Net instance counts include walls, floors and ceilings, which Volt's instance model does not predict, so the
counts are not comparable.

### Latency at Livox Mid-360-sized inputs (2026-12-06)

These are random subsets of 3 LiDAR-Net rooms (2 cm, colour zeroed) at the Mid-360's point budget: 200,000 points/s,
so 20 k points is one 0.1 s frame. Normals and superpoints are recomputed per subset. The table gives the median of
the 3 rooms, on this laptop GPU (throttled), with 1 view (`scripts/make_subsets.py`).

| Points | CPU prep (normals, superpoints) | Semantic model | Instance model | Peak GPU memory |
|---|---|---|---|---|
| 20 k | 0.15 s | 0.66 s | 0.47 s | 1.6 GiB |
| 50 k | 0.39 s | 0.95 s | 0.56 s | 2.0 GiB |
| 100 k | 0.82 s | 1.10 s | 0.62 s | 2.3 GiB |
| 200 k | 1.72 s | 1.55 s | 0.68 s | 2.5 GiB |

These numbers are timings only. A random subset of a whole-room map keeps all-round coverage, which a single sensor
frame does not have, so they say nothing about accuracy on real frames.

## Issues and fixes

| # | Issue | Fix |
|---|---|---|
| 1 | `uv sync` fails building `pointgroup_ops`: `fatal error: google/dense_hash_map: No such file or directory` (sparsehash headers missing) | Unpack Ubuntu's header-only `libsparsehash-dev` into `.deps/` without installing it (`apt download`, `dpkg -x`), then build with `CPATH` and `NVCC_APPEND_FLAGS=-I...` pointing there |
| 2 | The README asks for CUDA 12.6; the machine has the Ubuntu CUDA 12.4 toolkit and gcc 15 (too new for CUDA 12.4) | Build with `CUDA_HOME=/usr CC=gcc-13 CXX=g++-13`. torch accepts the 12.4 vs 12.6 minor mismatch; the CUDA 12.6 runtime comes from the torch wheels |
| 3 | The SceneFun3D toolkit's downloader imports `moviepy` at start-up, even for scans only | Run it with `uv run --with pandas --with 'moviepy>=2.0.0'` |
| 4 | One download stream from the ETH server ran at about 1 MB/s | `scripts/sf3d_download_val.sh` runs 4 downloader processes on disjoint chunks (`JOBS=4`) |
| 5 | `InsSegTester` writes binarised scores (0 or 1) to its benchmark files, so masks can't be ranked or thresholded | `scripts/infer_scannetpp_insseg.py` reuses the tester's model and loader and saves the real scores |
| 6 | The joint ScanNet++ config builds a distillation teacher and loads `weights/teacher_weights/joint_indoor_unet_teacher.pth` even for inference | Download it too (0.63 GB, `scripts/download_weights.sh`) |
| 7 | The laptop GPU heats to 86-89 °C under this load and throttles to 590-975 MHz (maximum 1635 MHz); a scene takes 10-15x longer than in the released log | None in software. `scripts/run_eval.py` logs temperature, SM clock and power to `gpu_samples.csv` |
| 8 | `scripts/run_eval.py` first crashed after the tester finished: the final AP line ends with a full stop, which the number pattern swallowed | Match whole decimals only |
| 9 | Upstream `SceneFun3DDataset.prepare_test_data` builds all 13 views × about 17 fragments of a scene in RAM, and the data loader prepares the next scene meanwhile. On 2026-12-05 at 20:10 the machine's available RAM fell from 60 GB to 1 GB, and `systemd-oomd` killed the GNOME session (memory pressure 95% > 50% for 20 s). That closed the desktop apps and every chat started from it. The PC itself kept running | `scripts/run_eval.py` swaps in `SceneFun3DDatasetLazy`, which builds the fragments one view at a time: same views, fragments and math, and it reproduces the upstream smoke-test numbers exactly. Job RAM peak is now 5-12 GB. Runs go as a detached `systemd-run --user` service with `MemoryMax=32G`, and a RAM guard stops the run if available memory falls below 16 GiB |
| 10 | A multi-hour run is lost if anything stops it | `ResumableSceneFun3DTester` saves each scene's prediction and skips saved scenes on a rerun; metrics come from the tester's own `associate_instances` and `evaluate_matches` over all saved scenes |
| 11 | On 2026-12-06 at 00:28 the NVIDIA driver logged `NVRM: nvAssertFailedNoLog: Assertion failed: 0 @ osapi.c:2116` and then `Error in service of callback`, while the run held 12.2 GB of GPU memory on scene 438775 (7.4 M points, `expandable_segments` allocator). The run then sat at 0% GPU use with one CPU core busy. A new process could use the GPU after the run was stopped | Safeguards in `scripts/run_eval.py`: a per-process GPU memory cap (`MAX_GPU_GIB`, 11), a scene that runs out of memory is skipped and listed in `result/failed/`, a watchdog stops a run whose log has not changed for `STALL_MIN` minutes, and the default allocator again. Tested on the smoke scene: a normal run passes, and a 3 GiB cap skips the scene cleanly |
| 12 | Normals estimated by Open3D have random signs. ScanNet++ normals come from meshes and face the room; random signs also broke up superpoints | `scripts/to_scannetpp.py` turns them to face the cloud's centre. Superpoints per scene fell by about 45% (467115: 9,313 to 5,339) |

## Commands

From the repo root, with the environment built (`uv sync` with the variables of issues 1-2).

```sh
bash scripts/sf3d_download_val.sh                       # SceneFun3D val: 30 visits, 2.46 GB
python pointcept/datasets/preprocessing/scenefun3d/preprocess_scenefun3d.py \
    --dataset_root data/scenefun3d_raw --output_root data/scenefun3d --num_workers 8
bash scripts/download_weights.sh                        # checkpoints, configs, the teacher

# Step 4 (13 views), run as a capped, detached service
systemd-run --user --unit=volt-eval-13view -p MemoryMax=32G -p MemorySwapMax=0 -p Nice=10 \
    --working-directory="$PWD" -E WANDB_MODE=disabled \
    -p StandardOutput=append:"$PWD/exp/scenefun3d/eval-13view.stdout.log" \
    -p StandardError=append:"$PWD/exp/scenefun3d/eval-13view.stdout.log" \
    .venv/bin/python scripts/run_eval.py --config-file configs/scenefun3d/semseg-volt-base.py --num-gpus 1 \
    --options save_path=exp/scenefun3d/eval-13view weight=weights/scenefun3d_volt_base/model_best.pth enable_wandb=False

# LiDAR proxies (steps 5-6 use these with the 1-view config; see scripts/run_queue.sh)
python scripts/make_lidar_proxy.py --src data/scenefun3d --dst data/scenefun3d_nocolor --variant nocolor
python scripts/make_lidar_proxy.py --src data/scenefun3d --dst data/scenefun3d_sub25 --variant sub25 --ratio 0.25 --seed 0
python scripts/make_lidar_proxy.py --src data/scenefun3d_sub25 --dst data/scenefun3d_nocolor_sub25 --variant nocolor

# LiDAR-Net zero-shot test (the input file is untrusted download data: read it with python -I)
python -I scripts/to_scannetpp.py --ply ~/Downloads/living/cloud_01_room04.ply --dst data/lidarnet/val --voxel 0.02
python -I scripts/to_scannetpp.py --ply ~/Downloads/living/cloud_01_room04.ply --dst data/lidarnet_nocolor/val \
    --voxel 0.02 --no-color
for v in "" _nocolor; do
  python scripts/run_eval.py --config-file weights/scannetpp_joint_base_semseg/config.py --num-gpus 1 --options \
      save_path=exp/lidarnet/semseg$v weight=weights/scannetpp_joint_base_semseg/model_best.pth \
      enable_wandb=False data.test.data_root=data/lidarnet$v
  python scripts/infer_scannetpp_insseg.py --config-file weights/scannetpp_volt_base_insseg/config.py --num-gpus 1 \
      --options save_path=exp/lidarnet/insseg$v weight=weights/scannetpp_volt_base_insseg/model_best.pth \
      enable_wandb=False data.test.data_root=data/lidarnet$v
done
python scripts/export_ply.py scannetpp --scenes cloud_01_room04 --data data/lidarnet/val \
    --sem exp/lidarnet/semseg/result --inst exp/lidarnet/insseg/result --out outputs/ply/lidarnet/color
python scripts/export_ply.py scannetpp --scenes cloud_01_room04 --data data/lidarnet/val \
    --sem exp/lidarnet/semseg_nocolor/result --inst exp/lidarnet/insseg_nocolor/result --out outputs/ply/lidarnet/nocolor
python scripts/render_compare.py --data data/lidarnet/val/cloud_01_room04 --top \
    --variant "with colour" outputs/ply/lidarnet/color --variant "colour zeroed" outputs/ply/lidarnet/nocolor \
    --out outputs/screenshots/lidarnet/cloud_01_room04.png

# All 33 LiDAR-Net rooms, 1 view (the no-colour copy was made with symlinks and a zero colour array)
ls ~/Downloads/living/*.ply | xargs -P 4 -I{} python -I scripts/to_scannetpp.py --ply {} --dst data/lidarnet/val --voxel 0.02
for v in "" _nocolor; do
  python scripts/run_eval.py --config-file configs/scannetpp/semseg-volt-joint-base-released-1view.py --num-gpus 1 \
      --options save_path=exp/lidarnet33/semseg$v weight=weights/scannetpp_joint_base_semseg/model_best.pth \
      enable_wandb=False data.test.data_root=data/lidarnet$v
  python scripts/infer_scannetpp_insseg.py --config-file weights/scannetpp_volt_base_insseg/config.py --num-gpus 1 \
      --options save_path=exp/lidarnet33/insseg$v weight=weights/scannetpp_volt_base_insseg/model_best.pth \
      enable_wandb=False data.test.data_root=data/lidarnet$v
done
python scripts/render_sheet.py --ply outputs/ply/lidarnet33/nocolor --title "colour zeroed (LiDAR-like)" \
    --out outputs/screenshots/lidarnet33/sheet_nocolor.png
```
