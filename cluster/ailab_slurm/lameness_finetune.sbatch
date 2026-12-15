#!/bin/bash
# AI-LAB (L4, 24 GB): end-to-end DINOv3 fine-tune (lameness_finetune.py), same settings as metacentrum/lameness_finetune.pbs.
# Always passes --resume, so a second job submitted with --dependency=afterany:<first> continues after the 12 h limit
# (exits at once if metrics.json already exists). Expected in $HOME: "Cow Detection/", cow_ft.sif, lameness_crops/s720/
# (crops + metadata.csv; only the clips of the chosen subset are needed).
#   sbatch --export=ALL,NAME=dinov3_ft4_720_side_induced,ARGS="--views side --sources induced" "Cow Detection/slurm/lameness_finetune.sbatch"
#SBATCH --job-name=cow-ft
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/lameness_ft_%j.out

set -euo pipefail
NAME=${NAME:?set NAME}
ARGS=${ARGS:-}
cd "$HOME"
if [ -f "runs/lameness_ft/$NAME/metrics.json" ]; then echo "$NAME already finished"; exit 0; fi
export TMPDIR=$HOME/tmp/$SLURM_JOB_ID; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE HF_DATASETS_CACHE
export SINGULARITYENV_HF_HOME=/opt/hf SINGULARITYENV_HF_HUB_CACHE=/opt/hf/hub SINGULARITYENV_HF_HUB_OFFLINE=1
export SINGULARITY_TMPDIR=$TMPDIR OMP_NUM_THREADS=2
nvidia-smi --query-gpu=name,memory.total --format=csv
# shellcheck disable=SC2086
singularity exec --nv --bind /ceph cow_ft.sif python "Cow Detection/lameness_finetune.py" --crops lameness_crops/s720 \
    --out runs/lameness_ft --name "$NAME" --batch 6 --accum 4 --workers 7 --epochs 15 --resume $ARGS
