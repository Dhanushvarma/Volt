#!/usr/bin/env bash
# The remaining GPU runs of RESULTS.md, one after another, once the 13-view evaluation service has stopped.
# Run it as a detached, memory-capped user service, so it keeps going if the chat that started it stops:
#   systemd-run --user --unit=volt-queue -p MemoryMax=32G -p MemorySwapMax=0 -p Nice=10 -p RuntimeMaxSec=24h \
#     --working-directory="$PWD" -p StandardOutput=append:"$PWD/exp/queue.log" \
#     -p StandardError=append:"$PWD/exp/queue.log" bash scripts/run_queue.sh
# SKIP_13VIEW=1 leaves the 13-view run as it is. GPU safeguards (MAX_GPU_GIB, STALL_MIN, ...) are in run_eval.py.
set -uo pipefail
cd "$(dirname "$0")/.."
export WANDB_MODE=disabled MAX_GPU_GIB=${MAX_GPU_GIB:-11} PARTIAL_METRICS=1
PY=.venv/bin/python
W=weights/scenefun3d_volt_base/model_best.pth

run() {
    echo "=== $(date '+%F %T') start: $*"
    "$@"
    echo "=== $(date '+%F %T') exit $?"
}

while systemctl --user is-active -q volt-eval-13view; do sleep 60; done

# Step 4: finish or resume the 13-view run if it stopped before its final metrics
if [ "${SKIP_13VIEW:-0}" != 1 ] && ! grep -q '"AP50"' exp/scenefun3d/eval-13view/eval_stats.json 2>/dev/null; then
    run $PY scripts/run_eval.py --config-file configs/scenefun3d/semseg-volt-base.py --num-gpus 1 \
        --options save_path=exp/scenefun3d/eval-13view weight=$W enable_wandb=False
fi

# Steps 5-6: 1-view baseline and LiDAR proxies (Dhanush chose 1 view for the proxies, 2026-12-05)
for v in "" _nocolor _sub25 _nocolor_sub25; do
    run $PY scripts/run_eval.py --config-file configs/scenefun3d/semseg-volt-base-1view.py --num-gpus 1 \
        --options save_path=exp/scenefun3d/eval-1view$v weight=$W enable_wandb=False \
        data.test.data_root=data/scenefun3d$v
done

# Step 7: ScanNet++ checkpoints on the 4 chosen scenes, with colour and colour zeroed, 1 view as on a robot
for v in "" _nocolor; do
    run $PY scripts/run_eval.py --config-file configs/scannetpp/semseg-volt-joint-base-released-1view.py \
        --num-gpus 1 --options save_path=exp/sf3d_scannetpp/semseg$v \
        weight=weights/scannetpp_joint_base_semseg/model_best.pth enable_wandb=False \
        data.test.data_root=data/sf3d_as_scannetpp$v
    run $PY scripts/infer_scannetpp_insseg.py --config-file weights/scannetpp_volt_base_insseg/config.py \
        --num-gpus 1 --options save_path=exp/sf3d_scannetpp/insseg$v \
        weight=weights/scannetpp_volt_base_insseg/model_best.pth enable_wandb=False \
        data.test.data_root=data/sf3d_as_scannetpp$v
done
echo "=== $(date '+%F %T') queue done"
