#!/bin/bash
# Benchmark of the pose pipeline with the CNN (pose_pipeline.py --classifier cnn, .venv-dlc) on the local RTX 3090.
# The CNN is the TrainC CPU rerun (runs/cnn/TrainC_cpu/export, made by cnn_export.py; inference runs on the GPU).
#   1. smoke test: 2 clips cut to 40 frames (stops here if it fails)
#   2. dataset boxes: 100 test clips
#   3. full benchmark: all 824 test clips, RF-DETR on every frame
# Log: logs/cnn_bench.log
cd "/home/ati/Desktop/cow/Cow Detection"
LOG=/home/ati/Desktop/cow/logs/cnn_bench.log
PYTHON=../.venv-dlc/bin/python
log() { echo "$(date '+%F %T') $*" >> $LOG; }

log "=== restart with the CPU reruns (TrainC_cpu)"
log "1. smoke test"
$PYTHON pose_pipeline.py --classifier cnn test --limit 2 --warmup 1 --max-frames 40 >> $LOG 2>&1 || { log "SMOKE TEST FAILED"; exit 1; }
log "2. dataset boxes, 100 clips"
$PYTHON pose_pipeline.py --classifier cnn test --limit 100 --gt-boxes >> $LOG 2>&1 || log "dataset-box check FAILED"
log "3. full benchmark, 824 clips"
$PYTHON pose_pipeline.py --classifier cnn test >> $LOG 2>&1 && log "CNN benchmark done" || log "full benchmark FAILED"
