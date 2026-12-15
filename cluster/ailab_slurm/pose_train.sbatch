#!/bin/bash
# AI-LAB: trains the 18-keypoint cow pose model (YOLO26-pose) on one L4, two runs one after another:
#   1. --holdout 6: 6 images kept out, gives an honest accuracy estimate (metrics.json)
#   2. all images:  the model used for pre-labelling the next CVAT round
# Expected in $HOME: "Cow Detection/", cow_train.sif, pose_data/seed_v2/ (pose_cvat.py pull output with
# full-cow boxes from pose_fix_boxes.py; the original boxes were only the keypoint extent).
# Submit from $HOME:
#   mkdir -p logs && sbatch "Cow Detection/slurm/pose_train.sbatch"
# Other data/model: sbatch --export=ALL,DATA=pose_data/seed_v2,MODEL=yolo26s-pose.pt ...
#SBATCH --job-name=cow-pose
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/pose_train_%j.out

set -euo pipefail
DATA=${DATA:-pose_data/seed_v2}
MODEL=${MODEL:-yolo26m-pose.pt}
EPOCHS=${EPOCHS:-300}
# 33-39 images: batch 4 gives ~8 updates per epoch (16 gave only 2, far too few to learn the skeleton)
BATCH=${BATCH:-4}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# the nodes' /tmp can be full, and they have no internet: settings, fonts (Arial.ttf, copied there
# beforehand; Ultralytics wants it for plots) and temp files live in $HOME
export YOLO_CONFIG_DIR=$HOME/.yolo_cfg/$SLURM_JOB_ID
export TMPDIR=$HOME/tmp/$SLURM_JOB_ID
mkdir -p "$YOLO_CONFIG_DIR/Ultralytics" "$TMPDIR"
cp -n "$HOME"/.yolo_fonts/*.ttf "$YOLO_CONFIG_DIR/Ultralytics/"
trap 'rm -rf "$TMPDIR"' EXIT

cd "$HOME"
run() { singularity exec --nv cow_train.sif python "Cow Detection/pose_train.py" --data "$DATA" --model "$MODEL" \
          --epochs "$EPOCHS" --batch "$BATCH" --workers "$SLURM_CPUS_PER_TASK" "$@"; }
run --holdout 6
run
