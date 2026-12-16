#!/bin/bash
# AI-LAB (L4): detector_video_eval.py predict on one shard of the test clips, in cow_rfdetr.sif (RF-DETR + COCO weights)
#   sbatch --export=ALL,KIND=rfdetr-coco,WEIGHTS=coco,NAME=rfdetr_large_coco,SHARD=0/6 "Cow Detection/slurm/detector_video_eval.sbatch"
# SIF= (default cow_rfdetr.sif; cow_train.sif has Ultralytics for yolo/yolo-coco), EXCLUDE= file of clips to skip.
# Needs in $HOME: "Cow Detection/", cow_rfdetr.sif, cow_lameness_dataset, final_dataset.
# Merge the shards with `detector_video_eval.py merge NAME`.
#SBATCH --job-name=cow-deteval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --output=logs/detector_video_eval_%j.out
set -euo pipefail
KIND=${KIND:?}; WEIGHTS=${WEIGHTS:?}; NAME=${NAME:?}; SHARD=${SHARD:?}
cd "$HOME"
export TMPDIR=$HOME/tmp/$SLURM_JOB_ID; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export SINGULARITY_TMPDIR=$TMPDIR OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv
singularity exec --nv --bind /ceph ${SIF:-cow_rfdetr.sif} python "Cow Detection/detector_video_eval.py" \
    predict "$KIND" "$WEIGHTS" --name "$NAME" --shard "$SHARD" --batch ${BATCH:-8} ${EXCLUDE:+--exclude "$EXCLUDE"}
