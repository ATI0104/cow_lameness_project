#!/bin/bash
# Builds ~/cow.sif from cow.def on a compute node (AI-LAB guide: build with --fakeroot via sbatch).
#   mkdir -p logs && sbatch "Cow Detection/slurm/build_container.sbatch"
#SBATCH --job-name=cow-build
#SBATCH --cpus-per-task=15
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/build_container.out

set -euo pipefail
export SINGULARITY_TMPDIR="$HOME/.singularity/tmp/"
export SINGULARITY_CACHEDIR="$HOME/.singularity/cache/"
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"

cd "$HOME"
singularity build --fakeroot cow.sif "Cow Detection/slurm/cow.def"
