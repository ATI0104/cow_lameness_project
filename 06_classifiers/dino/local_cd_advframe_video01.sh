#!/bin/bash
# Trains the main DINO model (dinov3_ft4_720_center_delta_advframe_video01: center_delta + per-frame video
# adversary 0.1) on the local RTX 3090, then runs the explain tests on it.
#   1. train     lameness_finetune.py on all views, 15 epochs -> runs/lameness_ft/<name>/
#   2. explain   lameness_explain.py tests, then summary and groups -> runs/lameness_explain/<name>/
# Log: logs/<name>_local.log. Stops if the training or the explain tests fail.
cd /home/ati/Desktop/cow
NAME=dinov3_ft4_720_center_delta_advframe_video01
PYTHON="$PWD/.venv-rfdetr/bin/python"
LOG=logs/${NAME}_local.log

# 1. training
echo "$(date '+%F %T') TRAIN START" >> $LOG
"$PYTHON" "Cow Detection/lameness_finetune.py" --crops lameness_crops/s720 --out runs/lameness_ft --name $NAME \
    --epochs 15 --batch 6 --accum 4 --workers 7 --center --delta --adv 0.1 --adv-target video --adv-at frame >> $LOG 2>&1 \
    || { echo "$(date '+%F %T') TRAIN FAILED" >> $LOG; exit 1; }
echo "$(date '+%F %T') TRAIN DONE" >> $LOG

# 2. explain tests on the test clips, then their summaries (without the warnings)
EXPLAIN_DIR=runs/lameness_explain/$NAME
mkdir -p $EXPLAIN_DIR
cd "Cow Detection"
"$PYTHON" lameness_explain.py --run ../runs/lameness_ft/$NAME tests --eval-batch 64 >> ../$LOG 2>&1 \
    || { echo "$(date '+%F %T') EXPLAIN FAILED" >> ../$LOG; exit 1; }
"$PYTHON" lameness_explain.py --run ../runs/lameness_ft/$NAME summary 2>&1 | grep -v -i warn > ../$EXPLAIN_DIR/summary_test.txt
"$PYTHON" lameness_explain.py --run ../runs/lameness_ft/$NAME groups 2>&1 | grep -v -i warn > ../$EXPLAIN_DIR/groups_test.txt
echo "$(date '+%F %T') EXPLAIN DONE" >> ../$LOG
