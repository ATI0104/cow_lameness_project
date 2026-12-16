#!/bin/bash
# every side-trained DINO run's best.pt on the 162 front/back test
# clips (logs/split_predict.py --split test --views front_back -> runs/lameness_ft/<name>/test_front_back_clips_ep<E>.csv).
# and are hardlinked into runs/lameness_ft/<name>/. One model at a time on the 3090. Log logs/dino_fb_eval.log.
cd /home/ati/Desktop/cow
B=backups/metacentrum_brno2_20261211/runs/lameness_ft
for n in dinov3_ft4_720_side_static dinov3_ft4_720_center_delta_side_static \
         dinov3_ft4_720_side dinov3_ft4_720_center_delta_side dinov3_ft4_720_center_delta_advframe_video01_side \
         dinov3_ft4_720_side_clinical dinov3_ft4_720_center_delta_side_clinical \
         dinov3_ft4_720_side_induced dinov3_ft4_720_center_delta_side_induced; do
    R=runs/lameness_ft/$n
    while [ ! -f $R/best.pt ] && [ ! -f $B/$n/best.pt ]; do sleep 30; done
    [ -f $R/best.pt ] || ln $B/$n/best.pt $R/best.pt
    echo "$(date '+%F %T') START $n"
    .venv-rfdetr/bin/python logs/split_predict.py $R --split test --views front_back 2>&1 | grep -vE "Warning|warn" | tail -2
    echo "$(date '+%F %T') END $n rc ${PIPESTATUS[0]}"
done
echo "$(date '+%F %T') all done"
