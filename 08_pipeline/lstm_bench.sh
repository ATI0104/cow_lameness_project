#!/bin/bash
# Benchmark of the pose pipeline with the BiLSTM (pose_pipeline.py, .venv-dlc) on the local RTX 3090.
# It waits until the GPU is free (the systemd user units cow-pipeline-bench and cow-regions-cd-adv have ended), then:
#   1. smoke test: 2 clips cut to 40 frames (stops here if it fails)
#   2. pose check: 100 test clips on the dataset boxes (the tracks should match ../pose_keypoints_dlc)
#   3. full benchmark: all 824 test clips, RF-DETR on every frame
# Log: logs/lstm_bench.log
cd "/home/ati/Desktop/cow/Cow Detection"
LOG=../logs/lstm_bench.log
PYTHON=../.venv-dlc/bin/python
log() { echo "$(date '+%F %T') $*" >> $LOG; }

log "waiting for the DINO benchmark"
while systemctl --user is-active -q cow-pipeline-bench || systemctl --user is-active -q cow-regions-cd-adv; do
    sleep 30
done
log "GPU free: $(nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader)"

log "1. smoke test"
$PYTHON pose_pipeline.py test --limit 2 --warmup 1 --max-frames 40 >> $LOG 2>&1 || { log "SMOKE TEST FAILED: stopping"; exit 1; }
log "2. pose check, 100 clips on the dataset boxes"
$PYTHON pose_pipeline.py test --limit 100 --gt-boxes >> $LOG 2>&1 || log "pose check FAILED"
log "3. full benchmark, 824 clips, detector on every frame"
$PYTHON pose_pipeline.py test >> $LOG 2>&1 && log "LSTM benchmark done" || log "full benchmark FAILED"
