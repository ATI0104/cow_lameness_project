#!/bin/bash
# AI-LAB: linear cow-identity probe on the frozen DINOv3 frame features (cow_id_probe.py). Minutes on one L4.
# Expected in $HOME: "Cow Detection/", cow_train.sif, lameness_features/dinov3_vitb16/.
#   mkdir -p logs runs && sbatch "Cow Detection/slurm/cow_id_probe.sbatch"
#SBATCH --job-name=cow-idprobe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/cow_id_probe_%j.out
set -euo pipefail
DATASET=${DATASET:-/ceph/project/cow_lameness_detection/dataset/cow_lameness_dataset}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TMPDIR=$HOME/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR" runs; trap 'rm -rf "$TMPDIR"' EXIT
cd "$HOME"
singularity exec --nv --bind /ceph cow_train.sif python "Cow Detection/cow_id_probe.py" \
    --features lameness_features/dinov3_vitb16 --dataset "$DATASET" --out runs/cow_id_probe.json
