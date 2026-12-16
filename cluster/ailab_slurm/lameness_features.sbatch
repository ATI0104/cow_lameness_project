#!/bin/bash
# AI-LAB: DINOv3 features for every clip frame (lameness_features.py) on one L4. Only needed if the
# features weren't copied from the local machine. Resumable: finished clips are skipped, so a job
# killed at the time limit can just be resubmitted.
# Expected in $HOME: "Cow Detection/", cow_train.sif, cow_lameness_dataset/ (or set DATASET).
# Submit from $HOME:
#   mkdir -p logs && sbatch "Cow Detection/slurm/lameness_features.sbatch"
# Other model: --export=ALL,MODEL=facebook/dinov3-vitl16-pretrain-lvd1689m,OUT=lameness_features/dinov3_vitl16
# (only ViT-B/16 is baked into cow_train.sif; other DINOv3 sizes need HF access from the node)
#SBATCH --job-name=cow-dinov3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/lameness_features_%j.out

set -euo pipefail
DATASET=${DATASET:-/ceph/project/cow_lameness_detection/dataset/cow_lameness_dataset}
OUT=${OUT:-lameness_features/dinov3_vitb16}
MODEL=${MODEL:-facebook/dinov3-vitb16-pretrain-lvd1689m}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd "$HOME"
singularity exec --nv --bind /ceph cow_train.sif python "Cow Detection/lameness_features.py" \
    --dataset "$DATASET" --out "$OUT" --model "$MODEL" --workers $((SLURM_CPUS_PER_TASK - 2))
