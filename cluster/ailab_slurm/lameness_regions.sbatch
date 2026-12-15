#!/bin/bash
# AI-LAB (L4): lameness_explain.py regions = heat-map attribution summed per DLC body part, on every test clip.
# Expected in $HOME: "Cow Detection/", cow_ft.sif, lameness_crops/s720/, cow_lameness_dataset/test/*.csv +
# metadata.csv, pose_keypoints_dlc/test/, runs/lameness_ft/<RUN>/best.pt (+ metrics.json). Resumable.
#   sbatch --export=ALL,RUN=dinov3_ft4_720_center_delta "Cow Detection/slurm/lameness_regions.sbatch"
#   (ARGS="--limit 2" for a smoke test). Output: runs/lameness_explain/<RUN>/regions_test.csv + summary
#   (RUN=dinov3_ft4_720, the default model, writes to runs/lameness_explain/ itself).
#SBATCH --job-name=cow-regions
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/lameness_regions_%j.out

set -euo pipefail
RUN=${RUN:?set RUN}
ARGS=${ARGS:-}
cd "$HOME"
export TMPDIR=$HOME/tmp/$SLURM_JOB_ID; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE HF_DATASETS_CACHE
export SINGULARITYENV_HF_HOME=/opt/hf SINGULARITYENV_HF_HUB_CACHE=/opt/hf/hub SINGULARITYENV_HF_HUB_OFFLINE=1
export SINGULARITY_TMPDIR=$TMPDIR OMP_NUM_THREADS=2
nvidia-smi --query-gpu=name,memory.total --format=csv
# shellcheck disable=SC2086
singularity exec --nv --bind /ceph cow_ft.sif python "Cow Detection/lameness_explain.py" \
    --run "runs/lameness_ft/$RUN" regions $ARGS
