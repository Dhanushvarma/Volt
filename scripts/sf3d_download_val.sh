#!/usr/bin/env bash
# Download the SceneFun3D val split (30 visits) with the official toolkit: 5 mm laser scans, crop masks and
# annotations, about 2.46 GB. Videos are not needed. Licence: non-commercial research use only.
# Usage, from the repo root: bash scripts/sf3d_download_val.sh [download_dir]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DL_DIR="$(realpath -m "${1:-$ROOT/data/scenefun3d_raw}")"
TOOLKIT="$ROOT/third_party/scenefun3d"
TOOLKIT_COMMIT=e37c166fb142f7224a276b0ae30b24e7b3b84eff  # SceneFun3D/scenefun3d main, 2025-04-17

[ -d "$TOOLKIT" ] || git clone https://github.com/SceneFun3D/scenefun3d.git "$TOOLKIT"
git -C "$TOOLKIT" checkout -q "$TOOLKIT_COMMIT"
mkdir -p "$DL_DIR"

JOBS=${JOBS:-4}  # parallel downloaders on disjoint chunks; one stream from the ETH server ran at about 1 MB/s

# The toolkit has no val-only split, so build a "custom" list of the 30 val visits. Volt's val list is identical to
# the toolkit's benchmark_file_lists/val_scenes.txt. The video id only selects the URL prefix for visit assets.
python3 - "$ROOT/pointcept/datasets/preprocessing/scenefun3d/meta_data/val_scenes.txt" \
    "$TOOLKIT/benchmark_file_lists/train_val_set_only_one_video.csv" "$DL_DIR/val_set_only_one_video.csv" \
    "$JOBS" <<'EOF'
import csv, sys
val = set(open(sys.argv[1]).read().split())
rows = [r for r in csv.DictReader(open(sys.argv[2])) if r["visit_id"] in val]
assert len(rows) == len(val) == 30, (len(rows), len(val))
jobs = int(sys.argv[4])
for path, part in [(sys.argv[3], rows)] + [(f"{sys.argv[3][:-4]}_chunk{i}.csv", rows[i::jobs]) for i in range(jobs)]:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["visit_id", "video_id"])
        w.writeheader()
        w.writerows(part)
EOF

# The downloader reads its CSV files relative to the toolkit root. It imports moviepy at load time (video assets).
# It skips files that already exist, so a rerun resumes.
cd "$TOOLKIT"
pids=()
for i in $(seq 0 $((JOBS - 1))); do
    uv run --no-project --python 3.12 --with pandas --with 'moviepy>=2.0.0' \
        python -m data_downloader.data_asset_download \
        --split custom --video_id_csv "$DL_DIR/val_set_only_one_video_chunk$i.csv" --download_dir "$DL_DIR" \
        --dataset_assets laser_scan_5mm crop_mask annotations > "$DL_DIR/download_chunk$i.log" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

n=$(find "$DL_DIR" -mindepth 2 -maxdepth 2 -type f \( -name '*_laser_scan.ply' -o -name '*_crop_mask.npy' \
    -o -name '*_annotations.json' \) | wc -l)
echo "Files: $n of 90; size: $(du -sh --apparent-size "$DL_DIR" | cut -f1)"
[ "$n" -eq 90 ]
