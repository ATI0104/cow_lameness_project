#!/bin/bash
# AI-LAB: grid of lameness classifier settings x heads, 5-fold CV by cow over train+val, test scored
# by the 5 fold models together. 10 array tasks (5 configs x lstm/transformer), one L4 each.
#   A_base          as the first round (reference, now cross-validated)
#   B_center        minus each clip's mean feature (removes the cow's look / background)
#   C_center_delta  + frame-to-frame differences (motion)
#   D_cd_w64        + 64-frame windows (5.1 s at stride 2 instead of 2.6 s)
#   E_cd_w64_reg    + dropout 0.5, hidden 128, feature noise 0.1, weight decay 0.1
# Results: runs/lameness/<config>_<head>/metrics.json ("cv" = out-of-fold, "test" = ensemble).
# Submit from $HOME:
#   mkdir -p logs && sbatch "Cow Detection/slurm/lameness_grid.sbatch"
#SBATCH --job-name=cow-lame-grid
#SBATCH --array=0-9
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/lameness_grid_%A_%a.out

set -euo pipefail
NAMES=(A_base B_center C_center_delta D_cd_w64 E_cd_w64_reg)
OPTS=("" "--center" "--center --delta" "--center --delta --window 64"
      "--center --delta --window 64 --dropout 0.5 --hidden 128 --noise 0.1 --wd 0.1")
HEADS=(lstm transformer)
i=${SLURM_ARRAY_TASK_ID:?}
CFG=$((i / 2))
HEAD=${HEADS[$((i % 2))]}
FEATURES=${FEATURES:-lameness_features/dinov3_vitb16}
DATASET=${DATASET:-/ceph/project/cow_lameness_detection/dataset/cow_lameness_dataset}
FOLDS=${FOLDS:-5}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TMPDIR=$HOME/tmp/${SLURM_ARRAY_JOB_ID}_$i
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

cd "$HOME"
# shellcheck disable=SC2086
singularity exec --nv --bind /ceph cow_train.sif python "Cow Detection/frozen_dino_train.py" --features "$FEATURES" \
    --dataset "$DATASET" --head "$HEAD" --folds "$FOLDS" --name "${NAMES[$CFG]}_$HEAD" ${OPTS[$CFG]}
