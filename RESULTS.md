# Volt on SceneFun3D val: evaluation results

This is an evaluation of the released Volt checkpoints (ECCV 2026) on Dhanush's desktop, from 2026-12-05 to 2026-12-06.
It is evaluation only.
- Data: SceneFun3D val. ScanNet++ is pending access approval. A zero-shot test on LiDAR-Net rooms was added at
  Dhanush's request, and on 2026-12-08 a test on real Livox Mid-360 data (TIERS `IndoorOffice2`, data CC BY 4.0).
- Code: work branch `scenefun3d-eval` of the fork `Dhanushvarma/Volt`, from upstream `8dcd608`.
- Licence: SceneFun3D is for non-commercial research use only. No data, PLYs or screenshots are in this repo; they
  are in `outputs/`, which git ignores.

Plan changes Dhanush made:
- The LiDAR proxies use 1 view (2026-12-05).
- The full 13-view benchmark stopped at 7 of 30 scenes, and the GPU time went to the LiDAR tests instead (2026-12-06).

## Summary

| Checkpoint (Hugging Face `KadirYilmaz/Volt`) | Dataset | Task | Metric: here vs README | Speed on this GPU | Peak GPU memory |
|---|---|---|---|---|---|
| `instance_segmentation/scenefun3d_volt_base` | SceneFun3D val | Functional-element instance segmentation (9 classes) | AP50, 13 views: 52.7 on 7 of 30 scenes vs README 53.7 on all 30. Per-scene mIoU matches the released log: 0.2880 vs 0.2894, 0.5484 vs 0.5494. 1 view: 46.4 on 28 scenes | 13 views: 1,301 s per scene (mean of 7; median 784). 1 view: 72 s per scene (mean of 28; median 56) | 1 view: 10.0 GiB allocated. 2 scenes needed more than the 11 GiB cap and were skipped. 13 views: about 12 GB (the run that hung) |
| `joint_training_base/scannetpp` (semantic, 100 classes) | 4 SceneFun3D val scenes; 33 LiDAR-Net rooms | Semantic segmentation, zero-shot | No ground truth for these classes (README: 51.7 val mIoU on ScanNet++) | 1 view: 8.6 s per SceneFun3D scene (0.8-2.2 M points at 1 cm); 1.0 s per LiDAR-Net room (65-429 k points at 2 cm) | 3.7 GiB allocated |
| `instance_segmentation/scannetpp_volt_base` (instance, 84 classes) | same | Instance segmentation, zero-shot | Pictures only (README: 53.1 val AP50 on ScanNet++) | 0.8-2.7 s per SceneFun3D scene; 0.38 s per LiDAR-Net room | 8.1 GiB (SceneFun3D, 1 cm); 3.1 GiB (LiDAR-Net, 2 cm) |

Speed and memory were measured on an RTX A5000 Laptop GPU (16 GB). It averaged about 850 MHz at 85 °C, against a
1635 MHz maximum, so it ran thermally throttled. In the 13-view protocol a scene takes 207-221 forward passes (13
views × about 16 fragments of a 5 mm scan on a 1 cm grid); with 1 view it takes about 15. A pass costs about 3.6 s
either way.

## Step 4: reproducing the SceneFun3D benchmark

| Run | Scenes | mAP | AP50 | AP25 | mIoU |
|---|---|---|---|---|---|
| README (authors, 13 views) | 30 | | 53.7 | | |
| Released log (13 views) | 30 | 39.65 | 53.65 | 57.70 | 52.13 |
| Here, 13 views | 7 | 37.94 | 52.69 | 54.07 | 46.82 |
| Here, 13 views | 6 (also done with 1 view) | 35.43 | 51.27 | 52.39 | 45.56 |
| Here, 1 view | the same 6 | 30.31 | 42.97 | 48.11 | 42.96 |
| Here, 1 view | 28 | 31.21 | 46.40 | 52.79 | 49.50 |

- **Setup check:** the point counts and fragment counts of the logged scenes match exactly, and the per-scene mIoU is
  within 0.15 points of the log. A full-set AP50 over all 30 scenes was not measured.
- **Effect of the test views:** on the 6 scenes run both ways, the 13-view averaging adds 8.3 points of AP50.
- **Extrapolation (an estimate only):** the 1-view AP50 on 28 scenes (46.4) plus that 8.3-point gap gives about 54.7,
  close to the README's 53.7.

## Steps 5 and 6: the LiDAR proxy (1 view, the same 28 scenes)

The variants:
- **Colour zeroed:** RGB set to 0, so the colour feature is 0 after Volt's `/255` normalisation.
- **25% of points:** a uniform random 25% of the points per scene (seed 0). Normals are re-estimated from the kept
  points, and the metrics are computed on the kept points.

| Input | mAP | AP50 | AP25 | mIoU | AP50 change |
|---|---|---|---|---|---|
| Full scan (baseline) | 31.21 | 46.40 | 52.79 | 49.50 | |
| Colour zeroed | 25.19 | 36.13 | 39.26 | 38.27 | −10.3 |
| 25% of points | 11.04 | 16.33 | 31.37 | 31.75 | −30.1 |
| Both | 3.29 | 5.06 | 5.56 | 16.88 | −41.3 |

What the table shows:
- **Colour** matters most for small, flat elements that only differ in colour from their surface:
  - rotate: AP50 22.9 → 10.8;
  - tip_push: 21.6 → 10.2;
  - hook_pull: 56.6 → 28.4.

  Elements with a clear shape hold better: pinch_pull goes 77.9 → 69.9 and hook_turn 71.0 → 59.3.
- **Density** hurts more than colour. With 25% of the points, AP25 stays at 31 while AP50 falls to 16, so Volt still
  finds roughly where the elements are, but the masks get coarse.
- **Both changes together** leave little: AP50 5.1. On a colour-free, sparse LiDAR, this SceneFun3D checkpoint is not
  usable for small functional elements.
- **Speed and memory with 25% of the points:** a scene drops to 41 s (8 passes instead of 15), but each pass still
  costs about 3.6 s, because most 1 cm cells still hold a point. Peak memory is 8.3 GiB allocated.

## Step 7: ScanNet++ checkpoints on SceneFun3D laser scans (pictures only)

The four scenes, chosen for their furniture:
- 467115: kitchen, dining and living room;
- 423452: dining and living room;
- 466841: a cluttered room;
- 466092: a living room.

They were converted with `scripts/to_scannetpp.py`: 1 cm points, normals facing the room, and point-cloud superpoints.
Both models ran with 1 view, with colour and with colour zeroed. Pictures: `outputs/screenshots/sf3d_scannetpp/`.

| Scene | Confident objects (score >= 0.3), with colour / colour zeroed | Main classes, with colour |
|---|---|---|
| 467115 | 64 / 47 | chair 5, ceiling lamp 4, plant 4, table 3, box 3, kitchen cabinet 3 |
| 423452 | 80 / 55 | book 10, chair 8, window 7, box 6, shelf 6, picture 6, table 5 |
| 466841 | 64 / 42 | box 17, book 7, window 5, pillow 4 |
| 466092 | 59 / 42 | picture 15, pillow 7, table 6, chair 4, sofa 2 |

What it gets right:
- Tables, chairs, sofas, beds, cabinets, dressers and bookshelves come out as separate objects with sensible classes,
  with and without colour.
- Dining chairs around a table are separated from the table and from each other.
- Boxes are found, 17 of them in the cluttered room.

What it gets wrong:
- Things on shelves (books, small boxes) merge or are missed. More of them drop without colour.
- Pictures and posters are found from their colour. Without colour, a flat picture on a wall is mostly lost.
- Windows and curtains sometimes swap labels.

Taken together, these laser scans resemble ScanNet++'s own scans (also tripod laser scanners), so they show many more
objects per room than the LiDAR-Net rooms do (59-80 against 1-22).

## Zero-shot on real LiDAR scans (LiDAR-Net, Dhanush's request on 2026-12-06)

The test used all 33 rooms of `~/Downloads/living`, 1.5-12 M points each, thinned to 2 cm (65-429 k points), with 1
view. Pictures:
- all rooms, colour zeroed: `outputs/screenshots/lidarnet33/sheet_nocolor.png`;
- three rooms in detail: `<room>_overview.png`;
- the first room, with 13 views: `outputs/screenshots/lidarnet/`.

| | With colour | Colour zeroed (channels 0, black) | Colour channels 128 (grey), added 2026-12-08 |
|---|---|---|---|
| Confident objects (score >= 0.3), all rooms | 379 | 291 (−23%) | 331 (−13%) |
| The same with duplicates merged | 369 | 281 (−24%) | 326 (−12%) |
| Most common classes | pillow 87, window 47, table 37, chair 29, cabinet 28, door 23 | pillow 81, window 43, table 29, chair 25, door 24, cabinet 19 | pillow 88, table 36, window 31, chair 28, cabinet 26, door 23 |

Two corrections from 2026-12-08:
- **Duplicates.** The instance model scores every pair of mask and class, so one mask can come back under two class
  names (for example "office chair" and "chair"). Merging masks that overlap by IoU >= 0.5 removes 5-10 objects per
  run. `scripts/object_pose.py` does this (`merge_duplicates`).
- **Grey works better than black.** With 128 in the colour channels the loss from missing colour halves. The instance
  model was never trained on black objects. Data: `scripts/recolor_scenes.py`.

| Speed per room (1 view, 2 cm, colour zeroed) | Mean | Max |
|---|---|---|
| Semantic model | 1.0 s | 3.1 s |
| Instance model | 0.38 s | 1.13 s |
| Peak GPU memory (instance model) | | 3.1 GiB |

What the pictures show:
- Beds come out as one object each, with their pillows as separate objects.
- Tables, chairs, sofas and desks separate.
- Kitchens give cabinet and counter blocks, a sink and a kettle. Bathrooms give a toilet, sink and cabinet. Corridors
  give only doors and windows.
- Without colour, small items drop out first.
- Errors:
  - long rail-like structures get called "window";
  - in sparse scans, cabinets come out as rough blocks;
  - a sectional sofa is one object.

LiDAR-Net counts its walls and floors as instances, which Volt does not predict, so the two counts cannot be compared.

### Latency at Livox Mid-360-sized inputs

These are random subsets of 3 LiDAR-Net rooms at the Mid-360's point budget of 200,000 points/s, so 20 k points
corresponds to one 0.1 s frame. Input is 2 cm, colour zeroed, 1 view, and normals and superpoints are recomputed per
subset. The table shows the median of the 3 rooms.

| Points | CPU prep (normals, superpoints) | Semantic model | Instance model | Peak GPU memory |
|---|---|---|---|---|
| 20 k | 0.15 s | 0.66 s | 0.47 s | 1.6 GiB |
| 50 k | 0.39 s | 0.95 s | 0.56 s | 2.0 GiB |
| 100 k | 0.82 s | 1.10 s | 0.62 s | 2.3 GiB |
| 200 k | 1.72 s | 1.55 s | 0.68 s | 2.5 GiB |

These numbers are timings only. A random subset of a whole-room map keeps all-round coverage, which a single sensor
frame does not have.

## Zero-shot on real Livox Mid-360 data (TIERS `IndoorOffice2`, 2026-12-08)

The data is one sequence of the TIERS multi-modal LiDAR dataset (`TIERS/multi_modal_lidar_dataset`, data CC BY 4.0):
a Livox Mid-360 on top of a sensor tower on a quadruped, upright, 1.31 m above the floor, walking 37.5 m through a
hall of about 26 x 11 m in 96 s. The bag is read with `rosbags` and registered with KISS-ICP, so no ROS is needed.
There are no object labels; the results are counts and pictures in `outputs/screenshots/tiers/`.

| Step | Result |
|---|---|
| Registration (KISS-ICP 1.3.0, LiDAR only, with motion compensation) | 957 scans in 123 s. Against motion capture, after a rigid alignment: 5.5 cm RMS, 4.5 cm mean |
| Vertical field of view, measured | −7.3° to +53.0°; 18% of the returns are below the horizon |
| Floor | 0.33% of all points; 8.2 m² seen in a hall of about 290 m² |
| A horizontal surface at height h is seen only beyond (1.31 m − h) / tan 7.3° | floor 10.2 m, chair seat (0.45 m) 6.7 m, table top (0.75 m) 4.4 m |

Three areas of the hall (`se`, `sw`, `nw`; 32-64 m² each) went to the ScanNet++ checkpoints at 2 cm, with four time
spans each. Objects with score >= 0.3, summed over the three areas, duplicates merged:

| Input | Points per area | Colour channels 0 | Colour channels 128 |
|---|---|---|---|
| Full map (957 scans) | 337-353 k | 17 (3 tables, 6 chairs) | 27 (4 tables, 17 chairs) |
| 10 s | 116-143 k | 5 | 11 |
| 1 s | 19-34 k | 2 | 2 |
| One scan | 2.0-4.2 k | 0 | 0 |

| Value in the colour channels, full map | 0 | 64 | 128 | 192 | 255 |
|---|---|---|---|---|---|
| Objects | 17 | 29 | 27 | 23 | 18 |
| Chairs | 6 | 18 | 17 | 15 | 8 |
| Tables | 3 | 3 | 4 | 4 | 5 |

What the pictures show (`hall.png`, `area_<name>.png`, `spans_<name>.png`):
- By eye the three areas hold roughly 30 chairs and roughly a dozen tables and desks. With grey, Volt marks 17 chairs
  and 4 desks. The round tables, seen only as rims, are missed.
- Black finds three monitors and one round table that grey misses. Grey finds 17 chairs against 6.
- The semantic model gets the walls right and labels the desk row with its monitors in `nw` well. Table rims in `se`
  come out as sofa, table and trash can.
- A synthetic flat floor at z = 0 did not help: 9 objects from the full map against 17 (colour channels 0).
- Tables appear as rims and legs and chairs as backrests, because the sensor looks down by 7° at most. 8 of the 13
  chair boxes in `se` are thinner than 0.25 m.

Speed per full-map area: 1.0 s for the normals and 2.9 s for the superpoints on the CPU, 0.75-1.2 s for the instance
model, 2.7 GiB of GPU memory.

## Issues and fixes

| # | Issue | Fix |
|---|---|---|
| 1 | `uv sync` fails building `pointgroup_ops`: `fatal error: google/dense_hash_map: No such file or directory` (sparsehash headers missing) | Unpack Ubuntu's header-only `libsparsehash-dev` into `.deps/` without installing it (`apt download`, `dpkg -x`), then build with `CPATH` and `NVCC_APPEND_FLAGS=-I...` pointing there |
| 2 | The README asks for CUDA 12.6; the machine has the Ubuntu CUDA 12.4 toolkit and gcc 15 (too new for CUDA 12.4) | Build with `CUDA_HOME=/usr CC=gcc-13 CXX=g++-13`. torch accepts the 12.4 vs 12.6 minor mismatch; the CUDA 12.6 runtime comes from the torch wheels |
| 3 | The SceneFun3D toolkit's downloader imports `moviepy` at start-up, even for scans only | Run it with `uv run --with pandas --with 'moviepy>=2.0.0'` |
| 4 | One download stream from the ETH server ran at about 1 MB/s | `scripts/sf3d_download_val.sh` runs 4 downloader processes on disjoint chunks (`JOBS=4`) |
| 5 | `InsSegTester` writes binarised scores (0 or 1) to its benchmark files, so masks can't be ranked or thresholded | `scripts/infer_scannetpp_insseg.py` reuses the tester's model and loader and saves the real scores |
| 6 | The joint ScanNet++ config builds a distillation teacher and loads `weights/teacher_weights/joint_indoor_unet_teacher.pth` even for inference | Download it too (0.63 GB, `scripts/download_weights.sh`) |
| 7 | The laptop GPU heats to 85-89 °C under this load and throttles to about 850 MHz (maximum 1635 MHz). A scene takes 10-15x longer than in the released log | None in software. `scripts/run_eval.py` logs temperature, SM clock and power to `gpu_samples.csv` |
| 8 | `scripts/run_eval.py` first crashed after the tester finished: the final AP line ends with a full stop, which the number pattern swallowed | Match whole decimals only |
| 9 | Upstream `SceneFun3DDataset.prepare_test_data` builds all 13 views × about 17 fragments of a scene in RAM, and the data loader prepares the next scene meanwhile. On 2026-12-05 at 20:10 the machine's available RAM fell from 60 GB to 1 GB, and `systemd-oomd` killed the GNOME session (memory pressure 95% > 50% for 20 s). That closed the desktop apps and every chat started from it. The PC itself kept running | `scripts/run_eval.py` swaps in `SceneFun3DDatasetLazy`, which builds the fragments one view at a time: same views, fragments and math, and it reproduces the upstream smoke-test numbers exactly. Job RAM peak is now 5-12 GB. Long runs go as a detached `systemd-run --user` service with `MemoryMax=32G`, and a RAM guard stops a run if available memory falls below 16 GiB |
| 10 | A multi-hour run is lost if anything stops it | `ResumableSceneFun3DTester` saves each scene's prediction and skips saved scenes on a rerun; metrics come from the tester's own `associate_instances` and `evaluate_matches` |
| 11 | On 2026-12-06 at 00:28 the NVIDIA driver logged `NVRM: nvAssertFailedNoLog: Assertion failed: 0 @ osapi.c:2116` and `Error in service of callback`, while the run held 12.2 GB of GPU memory on scene 438775 (7.4 M points, `expandable_segments` allocator). The run then sat at 0% GPU use with one CPU core busy. A new process could use the GPU after the run was stopped | Safeguards in `scripts/run_eval.py`: a per-process GPU memory cap (`MAX_GPU_GIB`, 11); a scene that runs out of memory is skipped and listed in `result/failed/`; a watchdog stops a run whose log has not changed for `STALL_MIN` minutes; and the default allocator again. No driver errors since |
| 12 | Under the 11 GiB cap, the two largest scenes (467115 with 8.5 M points, 438775 with 7.4 M) do not fit at full density and are skipped | Variants are compared on the same 28 scenes (`METRICS_SCENES`), and 1 vs 13 views on the same 6 |
| 13 | Open3D normals have random signs. ScanNet++ normals come from meshes and face the room; random signs also broke up superpoints | `scripts/to_scannetpp.py` turns them to face the cloud's centre. Superpoints per scene fell by about 45% (467115: 9,313 → 5,339) |
| 14 | `infer_scannetpp_insseg.py` kept the previous scene's GPU tensors, so the second scene ran out of memory under the cap | Free them, and empty the cache between scenes; skip a scene that still does not fit; resume from saved scenes |
| 15 | `METRICS_SCENES` first filtered the run but not the final scoring, which scored every saved scene | Score only the listed scenes; the matched-set numbers above come from the fixed version |

## Commands

From the repo root. Build the environment first with `uv sync` and the variables of issues 1-2:
`CPATH=$PWD/.deps/sparsehash/usr/include NVCC_APPEND_FLAGS=-I$PWD/.deps/sparsehash/usr/include CUDA_HOME=/usr CC=gcc-13 CXX=g++-13 TORCH_CUDA_ARCH_LIST=8.6 uv sync`.

```sh
export WANDB_MODE=disabled
bash scripts/sf3d_download_val.sh                       # SceneFun3D val: 30 visits, 2.46 GB
python pointcept/datasets/preprocessing/scenefun3d/preprocess_scenefun3d.py \
    --dataset_root data/scenefun3d_raw --output_root data/scenefun3d --num_workers 8
bash scripts/download_weights.sh                        # checkpoints, configs, the teacher

# LiDAR-proxy data
python scripts/make_lidar_proxy.py --src data/scenefun3d --dst data/scenefun3d_nocolor --variant nocolor
python scripts/make_lidar_proxy.py --src data/scenefun3d --dst data/scenefun3d_sub25 --variant sub25 --ratio 0.25 --seed 0
python scripts/make_lidar_proxy.py --src data/scenefun3d_sub25 --dst data/scenefun3d_nocolor_sub25 --variant nocolor

# Step 7 scenes in ScanNet++ format (the colour-zeroed copy uses symlinks and a zero colour array)
for s in 467115 423452 466841 466092; do
  python scripts/to_scannetpp.py --sf3d data/scenefun3d/val/$s --dst data/sf3d_as_scannetpp/val --voxel 0.01
done

# All GPU runs, as a capped, detached service (13-view run left out with SKIP_13VIEW=1)
systemd-run --user --unit=volt-queue -p MemoryMax=32G -p MemorySwapMax=0 -p Nice=10 \
    --working-directory="$PWD" -E SKIP_13VIEW=1 \
    -p StandardOutput=append:"$PWD/exp/queue.log" -p StandardError=append:"$PWD/exp/queue.log" \
    bash scripts/run_queue.sh

# The 13-view benchmark run (resumes from saved scenes)
python scripts/run_eval.py --config-file configs/scenefun3d/semseg-volt-base.py --num-gpus 1 \
    --options save_path=exp/scenefun3d/eval-13view weight=weights/scenefun3d_volt_base/model_best.pth enable_wandb=False

# Scoring on a fixed scene set from saved predictions, e.g. the 25% run on the 28 full-density scenes
# (save_path's result/scenes links to the run's saved scenes)
METRICS_SCENES=<comma-separated names> PARTIAL_METRICS=1 python scripts/run_eval.py \
    --config-file configs/scenefun3d/semseg-volt-base-1view.py --num-gpus 1 \
    --options save_path=exp/scenefun3d/metrics/sub25_28 weight=weights/scenefun3d_volt_base/model_best.pth \
    enable_wandb=False data.test.data_root=data/scenefun3d_sub25

# Pictures and PLYs: SceneFun3D functional elements, and the ScanNet++ checkpoints on the same scenes
python scripts/export_ply.py sf3d --scenes 423452 466841 466092 --data data/scenefun3d/val \
    --submit exp/scenefun3d/eval-1view/result/submit --out outputs/ply/scenefun3d
python scripts/render_views.py sf3d --scenes 423452 466841 466092 --ply outputs/ply/scenefun3d \
    --data data/scenefun3d/val --out outputs/screenshots/scenefun3d
python scripts/export_ply.py scannetpp --scenes 467115 423452 466841 466092 --data data/sf3d_as_scannetpp/val \
    --sem exp/sf3d_scannetpp/semseg/result --inst exp/sf3d_scannetpp/insseg/result --out outputs/ply/sf3d_scannetpp/color
python scripts/render_compare.py --data data/sf3d_as_scannetpp/val/423452 --no-gt \
    --variant "with colour" outputs/ply/sf3d_scannetpp/color --variant "colour zeroed" outputs/ply/sf3d_scannetpp/nocolor \
    --out outputs/screenshots/sf3d_scannetpp/423452.png

# LiDAR-Net zero-shot (the input files are untrusted download data: read them with python -I)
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

# Latency at Mid-360-sized inputs
python scripts/make_subsets.py --src data/lidarnet/val --dst data/latency/val \
    --scenes cloud_01_room04 cloud_04_room03 cloud_01_room08 --counts 20000 50000 100000 200000

# Real Mid-360 data (TIERS IndoorOffice2). The bag is untrusted download data: read it with python -I
uv run --no-project --python 3.12 --with rosbags --with kiss-icp --with numpy --with scipy python -I \
    scripts/tiers_register.py ~/Downloads/IndoorOffice2_dataset.bag data/tiers/IndoorOffice2
python scripts/tiers_make_scenes.py level data/tiers/IndoorOffice2 --yaw-deg -10.6 --floor-range -1.45 -1.15
python scripts/tiers_make_scenes.py scenes data/tiers/IndoorOffice2 --dst data/tiers_scenes/val \
    --crop se:15.5:22.8:-7.2:0.2 sw:-2.9:7.2:-7.3:-1.0 nw:-2.9:7.2:1.2:4.4 --variants map 10s 1s scan
python scripts/recolor_scenes.py --src data/tiers_scenes/val --dst data/tiers_color/val --values 64 128 192 255 \
    --scenes se_map sw_map nw_map
python scripts/recolor_scenes.py --src data/tiers_scenes/val --dst data/tiers_color/val --values 128 \
    --scenes se_10s sw_10s nw_10s se_1s sw_1s nw_1s se_scan sw_scan nw_scan
for d in tiers_scenes:tiers tiers_color:tiers_color; do
  python scripts/infer_scannetpp_insseg.py --config-file weights/scannetpp_volt_base_insseg/config.py --num-gpus 1 \
      --options save_path=exp/${d#*:}/insseg weight=weights/scannetpp_volt_base_insseg/model_best.pth \
      enable_wandb=False data.test.data_root=data/${d%%:*}
  python scripts/run_eval.py --config-file configs/scannetpp/semseg-volt-joint-base-released-1view.py --num-gpus 1 \
      --options save_path=exp/${d#*:}/semseg weight=weights/scannetpp_joint_base_semseg/model_best.pth \
      enable_wandb=False data.test.data_root=data/${d%%:*}
done
python scripts/tiers_render.py hall --data data/tiers/IndoorOffice2 --fill 128 --out outputs/screenshots/tiers/hall.png
python scripts/tiers_render.py area --area se --view -0.75 0.25 0.7 --out outputs/screenshots/tiers/area_se.png
python scripts/tiers_render.py spans --area se --view -0.75 0.25 0.7 --out outputs/screenshots/tiers/spans_se.png
python scripts/object_pose.py --inst exp/tiers_color/insseg/result --data data/tiers_color/val --room nw_map_c128

# LiDAR-Net rooms with grey in the colour channels
python scripts/recolor_scenes.py --src data/lidarnet_nocolor/val --dst data/lidarnet_grey/val --values 128 --plain-names
python scripts/infer_scannetpp_insseg.py --config-file weights/scannetpp_volt_base_insseg/config.py --num-gpus 1 \
    --options save_path=exp/lidarnet33/insseg_grey weight=weights/scannetpp_volt_base_insseg/model_best.pth \
    enable_wandb=False data.test.data_root=data/lidarnet_grey
```

## Files

| Path | What |
|---|---|
| `scripts/` | Download, evaluation wrapper and queue, LiDAR-proxy data, ScanNet++-format conversion, instance inference, PLY export, pictures, latency subsets |
| `scripts/tiers_register.py`, `tiers_make_scenes.py`, `tiers_render.py`, `recolor_scenes.py` | The Mid-360 test: bag reading and KISS-ICP registration, levelling and Volt inputs, pictures, constant-colour copies |
| `scripts/object_pose.py` | Upright boxes from the instance masks, with duplicates merged |
| `configs/scenefun3d/semseg-volt-base-1view.py`, `configs/scannetpp/semseg-volt-joint-base-released-1view.py` | One-view versions of the released test configs |
| `exp/` (git-ignored) | Test logs, per-scene predictions, `eval_stats.json`, `gpu_samples.csv` |
| `outputs/ply/`, `outputs/screenshots/` (git-ignored) | Coloured PLYs (with integer `label` and `instance` fields) and pictures |
