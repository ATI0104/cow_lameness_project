#!/bin/bash
# Trains the main DINO model's setting (center_delta + per-frame video adversary 0.1) on side views from static
# cameras only (Table 7.5, "Side, static camera"), on the local RTX 3090. Training only, like the other subset runs
# (about 7.5 h).
# It waits until the GPU is free: the systemd user units cow-pipeline-bench, cow-regions-cd-adv and cow-lstm-bench
# must have ended, and the file logs/HOLD_side_static must not exist (create it to hold the training back).
# Log: logs/<name>_local.log
cd /home/ati/Desktop/cow
NAME=dinov3_ft4_720_center_delta_advframe_video01_side_static
LOG=logs/${NAME}_local.log

# wait for the GPU
while systemctl --user is-active -q cow-pipeline-bench || systemctl --user is-active -q cow-regions-cd-adv \
        || systemctl --user is-active -q cow-lstm-bench || [ -e logs/HOLD_side_static ]; do
    sleep 60
done

echo "$(date '+%F %T') TRAIN START" >> $LOG
.venv-rfdetr/bin/python "Cow Detection/lameness_finetune.py" --crops lameness_crops/s720 --out runs/lameness_ft --name $NAME \
    --epochs 15 --batch 6 --accum 4 --workers 7 --center --delta --adv 0.1 --adv-target video --adv-at frame \
    --views side --cameras static >> $LOG 2>&1 && echo "$(date '+%F %T') TRAIN DONE" >> $LOG || echo "$(date '+%F %T') TRAIN FAILED" >> $LOG
