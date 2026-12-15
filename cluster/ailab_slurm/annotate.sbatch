#!/bin/bash
# AI-LAB (hpc.aau.dk): shards 1..8 of a 9-way split, one L4 each; shard 0 runs on the local 3090:
#   .venv/bin/python "Cow Detection/batch_annotate.py" clinical_25fps clinical_bbox --shard 0/9
# Expected layout in $HOME: "Cow Detection/", sam3.pt (the script loads it from the parent of
# its own folder), cow.sif, clinical_bbox/ (copied from local, so finished videos are skipped).
# Submit from $HOME:
#   mkdir -p logs && sbatch "Cow Detection/slurm/annotate.sbatch"
# A task killed at the time limit loses only the video it was on (CSV writes are atomic);
# resubmitting resumes, because videos with an output CSV are skipped.
# If job arrays are disabled, strip the --array line and submit one job per shard:
#   for k in $(seq 1 8); do sed '/--array/d' "Cow Detection/slurm/annotate.sbatch" |
#     sbatch --export=ALL,SHARD=$k --output=logs/annotate_$k.out; done
#SBATCH --job-name=cow-lameness-annotation
#SBATCH --array=1-8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH --output=logs/annotate_%a.out

set -euo pipefail
INPUT=${INPUT:-/ceph/project/cow_lameness_detection/dataset/clinical_25fps}
OUTPUT=${OUTPUT:-$HOME/clinical_bbox}
SHARDS=${SHARDS:-9}
# shard from the array index, or from SHARD=k if submitted as separate jobs (arrays disabled)
SHARD=${SLURM_ARRAY_TASK_ID:-${SHARD:?set SHARD when not submitting as an array}}

# own Ultralytics settings dir per task, so 8 processes don't write the same settings.json
export YOLO_CONFIG_DIR=/tmp/yolo_cfg_${SLURM_JOB_ID}_$SHARD
mkdir -p "$YOLO_CONFIG_DIR"
# torch/OpenCV size their thread pools by the node's 128 cores, not the few we get
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENCV_FOR_THREADS_NUM=$SLURM_CPUS_PER_TASK

cd "$HOME"
singularity exec --nv --bind /ceph cow.sif \
    python "Cow Detection/batch_annotate.py" "$INPUT" "$OUTPUT" --shard "$SHARD/$SHARDS"
