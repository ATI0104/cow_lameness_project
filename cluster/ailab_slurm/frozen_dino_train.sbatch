#!/bin/bash
# AI-LAB: trains the two temporal lameness classifiers (LSTM, transformer) on the DINOv3
# features, one array task per head, each on one L4 (they are small: minutes to an hour).
# Expected in $HOME: "Cow Detection/", cow_train.sif, lameness_features/dinov3_vitb16/ (from
# lameness_features.py, local or lameness_features.sbatch) and metadata.csv of the dataset copy in /ceph/project (DATASET=...).
# Submit from $HOME:
#   mkdir -p logs && sbatch "Cow Detection/slurm/frozen_dino_train.sbatch"
# Extra options for all heads, e.g. static clips only:
#   sbatch --export=ALL,EXTRA="--camera static" "Cow Detection/slurm/frozen_dino_train.sbatch"
# If job arrays are disabled: for h in lstm transformer; do sed '/--array/d' ... |
#   sbatch --export=ALL,HEAD=$h; done
#SBATCH --job-name=cow-lameness
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/frozen_dino_train_%A_%a.out

set -euo pipefail
HEADS=(lstm transformer)
HEAD=${HEAD:-${HEADS[${SLURM_ARRAY_TASK_ID:?set HEAD when not submitting as an array}]}}
FEATURES=${FEATURES:-lameness_features/dinov3_vitb16}
DATASET=${DATASET:-/ceph/project/cow_lameness_detection/dataset/cow_lameness_dataset}
EXTRA=${EXTRA:-}
TAG=${TAG:-}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TMPDIR=$HOME/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

cd "$HOME"
# shellcheck disable=SC2086
singularity exec --nv --bind /ceph cow_train.sif python "Cow Detection/frozen_dino_train.py" --features "$FEATURES" \
    --dataset "$DATASET" --head "$HEAD" --name "${HEAD}${TAG}" $EXTRA
