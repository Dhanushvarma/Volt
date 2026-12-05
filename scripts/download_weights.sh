#!/usr/bin/env bash
# Download the released Volt checkpoints used in RESULTS.md (model_best.pth plus config, and the log where useful)
# from Hugging Face KadirYilmaz/Volt into weights/<name>/. About 4.3 GB.
# Usage, from the repo root: bash scripts/download_weights.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HF=https://huggingface.co/KadirYilmaz/Volt/resolve/main/Volt_experiments

get() {  # get <local name> <experiment dir> <files...>
    local name=$1 exp=$2
    shift 2
    mkdir -p "$ROOT/weights/$name"
    for f in "$@"; do
        curl -sS -L --fail --retry 3 -C - -o "$ROOT/weights/$name/$(basename "$f")" "$HF/$exp/$f"
    done
}

get scenefun3d_volt_base instance_segmentation/scenefun3d_volt_base config.py train.log model/model_best.pth
get scannetpp_joint_base_semseg joint_training_base/scannetpp config.py model/model_best.pth
get scannetpp_volt_base_insseg instance_segmentation/scannetpp_volt_base config.py model/model_best.pth
# The joint ScanNet++ config builds a distillation teacher and loads its weights even for inference (0.63 GB)
mkdir -p "$ROOT/weights/teacher_weights"
curl -sS -L --fail --retry 3 -C - -o "$ROOT/weights/teacher_weights/joint_indoor_unet_teacher.pth" \
    "https://huggingface.co/KadirYilmaz/Volt/resolve/main/teacher_weights/joint_indoor_unet_teacher.pth"
ls -la "$ROOT"/weights/*/
