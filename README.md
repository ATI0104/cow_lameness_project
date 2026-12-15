# Vision-based lameness detection in cows: code

The scripts behind the worksheet, in the order the pipeline runs.

YOU NEED TO CHECK THESE FILES BEFORE SUBMISSION:
- 06_classifiers/cnn/ - make them save the trained model
- See line 146 in this document
## Layout

```
hand_in/
├── README.md
├── env.sh                    source it: puts every code folder on PYTHONPATH (scripts import each other by module name)
├── environments/             pip freeze of the three Python 3.12 environments that were used
│   ├── requirements_main.txt   .venv: SAM 3 / Ultralytics, CVAT, dataset, DINOv3, CNN, BiLSTM, evaluation
│   ├── requirements_dlc.txt    .venv-dlc: DeepLabCut 3 (pose), pose + LSTM/CNN pipeline
│   └── requirements_rfdetr.txt .venv-rfdetr: RF-DETR training/evaluation, DINOv3 fine-tuning
├── 01_preprocessing/         raw videos -> dataset video
│   ├── gopros.py               sort the already cut induced-lameness videos by lameness score
│   ├── create_segments_induced.py    cut the walking segments, filed by score (induced)
│   ├── create_segments_clinical.py   the same for the clinical videos
│   └── convert_fps.py          re-encode every video to the lowest common frame rate (25 fps was used)
├── 02_box_annotation/        automatic cow boxes (machine ground truth)
│   ├── sam3_semantic_track.py  SAM 3 text-prompted ("cow") tracking: the box generator used
│   ├── batch_annotate.py       sam3_semantic_track on every video of a folder
│   └── qc_gt.py                flags clips with missing / wrong boxes for review
├── 03_dataset/               final dataset (Section: data split)
│   ├── gt_review.py            machine GT vs CVAT review, merges the reviewed tracks (shared helper)
│   ├── build_dataset.py        camera motion (static/handheld), clips, view labels, split by cow, balancing, export
│   └── multi_cow.py            frames with more than one cow visible
├── 04_detector/              cow detector (Section: cow detection)
│   ├── detector_data.py        creates detector dataset (every 20th frame + boxes from the dataset)
│   ├── train_rfdetr.py         RF-DETR fine-tuning (final detector: RF-DETR Large)
│   ├── train_yolo.py           YOLO26 baseline on the same data
│   ├── detector_image_eval.py  test images (every 20th frame): mAP, P/R
│   ├── detector_video_eval.py  every frame of the test clips
│   └── detector_photo_eval.py  photos from another farm (used to compare the 2 finetuned detectors, on unknown images)
├── 05_pose/                  keypoints (Section: pose estimation)
│   ├── pose_seed_frames.py     picks frames to annotate
│   ├── pose_prelabel.py        zero-shot SuperAnimal pre-labels, mapped to the 18-point skeleton
│   ├── yolo_pose/              YOLO26x-pose: dataset, training, mAP with Ultralytics' scoring
│   ├── tleap/                  T-LEAP trained from scratch (own README.md: commands, protocol rules, paths):
│   │                           tleap_lib.py (shared: data, crop, heatmaps, masked loss, metrics),
│   │                           train_static.py (runs 1-4), train_seq.py + tleap_seq.py + prep_frames.py
│   │                           (temporal run 5, interrupted at epoch 41), check_crops.py (labelled frame ->
│   │                           clip frame), eval_run.py (per-keypoint / view / camera evaluation);
│   │                           needs the network code of github.com/hrussel/t-leap (--repo)
│   ├── dlc/                    DeepLabCut SuperAnimal-Quadruped fine-tuning, keypoints for
│   │                           the whole dataset (pose_dlc_dataset.py), zero-shot 39-point keypoints
│   │                           (pose_superanimal_dataset.py), standalone predict.py
│   └── compare/                pose_yolo_vs_dlc.py: DLC vs YOLO26x-pose on the 30 held-out frames (PCK, Table 6.11)
├── 06_classifiers/
│   ├── cnn/                    1D CNN + BiGRU + attention (TrainC = all views, TrainSS = side static,
│   │   │                       TrainSSH = side static + handheld, TrainSSH3 = side, scores 0-1 = healthy)
│   │   └── reruns/             the reruns behind the report's CNN numbers (CPU, same seeds), export for
│   │                           the pipeline, scoring on all views (front/back table)
│   ├── bilstm/                 BiLSTM on the DLC tracks: gait_lib.py (shared), lstm_cv.py (CV + final),
│   │                           export_lstm_weights.py, run_lstm_subset.py (view subsets), metadata baselines,
│   │                           single-clip inference (infer_clip.py)
│   └── dino/                   DINOv3 ViT-B/16 + temporal head
│       ├── lameness_crops.py     720 px square cow-crop videos
│       ├── lameness_finetune.py  end-to-end fine-tuning (main model and all fine-tuned runs)
│       ├── lameness_features.py, frozen_dino_train.py   frozen backbone: features + temporal heads (LSTM / transformer)
│       └── local_cd_advframe_video01*.sh   the main model's training run (all data / side + static)
├── 07_explain/               what the DINO models look at (Section: discussion)
│   ├── lameness_explain.py     shuffled / frozen frames, masked body parts, heat maps, regions
│   ├── lameness_silhouette.py  the model on flat-colour SAM 3 silhouettes
│   ├── cow_id_probe.py         how much cow identity the frozen features carry (Section 6.5.7)
│   └── cow_mesh_regions.py, cow_mesh_render.py   attention per body part on a 3D cow (Blender)
├── 08_pipeline/              end to end on a video, with timing
│   ├── lameness_pipeline.py    video -> RF-DETR -> crops -> DINOv3 -> P(lame)
│   ├── pose_pipeline.py        video -> RF-DETR -> DLC keypoints -> BiLSTM or CNN -> P(lame)
│   └── lstm_bench.sh, cnn_bench.sh   the benchmark runs of the pose pipeline
├── 09_evaluation/            numbers and tables of the Results and Discussion chapters
│   ├── split_predict.py        a run's best.pt on any split / view subset -> per-clip predictions
│   ├── export_predictions.py, adv_table.py, explain_table.py, cdadv_numbers.py
│   ├── dino_fb_eval.sh         side-trained DINO on the front/back clips
│   └── discussion/             model comparison (compare.py, discussion_tables.py: cow-bootstrap CIs, paired
│                               differences), Table 7.4 rows for any model (table74.py), front/back table
└── cluster/                  job scripts and container definitions as used
    ├── ailab_slurm/            AI-LAB (Slurm): annotation, features, heads, fine-tuning, explain, pose
    └── metacentrum/            Metacentrum (PBS): fine-tuning, explain
```

## Setup

Tested on Linux with Python 3.12. Three virtual environments were used, because DeepLabCut and RF-DETR pin
different package versions:

```bash
python3.12 -m venv .venv        && .venv/bin/pip install -r environments/requirements_main.txt
python3.12 -m venv .venv-dlc    && .venv-dlc/bin/pip install -r environments/requirements_dlc.txt
python3.12 -m venv .venv-rfdetr && .venv-rfdetr/bin/pip install -r environments/requirements_rfdetr.txt
source env.sh
```

The cluster jobs ran in Apptainer images built from the `.def` files in `cluster/`. Each script should give its usage (`python <script> --help` for the options).

## Running order

Each step reads the previous step's output from the data folder. The exact options are in each script's docstring
(`python <script> --help`).

1. **Pre-processing** (`01_preprocessing`): `gopros.py` sorts the induced-lameness videos by score,
   `create_segments_induced.py` and `create_segments_clinical.py` cut the walking segments (filed by score, or
   lame / control), and `convert_fps.py` re-encodes everything to 25 fps.
2. **Boxes** (`02_box_annotation`): `batch_annotate.py` runs SAM 3 (`sam3_semantic_track.py`) on every video,
   and `qc_gt.py` flags clips with missing or wrong boxes for the review.
3. **Review and dataset** (`03_dataset`), after the boxes are reviewed in CVAT:
   1. `gt_review.py dump`, `eval`, `merge`, `push`: read the review from CVAT and choose the final boxes per video.
   2. `multi_cow.py`: frames with more than one cow (`final_dataset/multi_cow_frames.csv`).
   3. `build_dataset.py clips`, `encode`, `finalize`, `split --balance-induced`, `export`: clips, box CSVs, the
      split by cow and `cow_lameness_dataset/` with `metadata.csv`. `clips` also labels each video static or
      handheld from the camera motion (optical flow in the top corners, cached in
      `final_dataset/camera_motion.csv`, so a rerun only measures new videos) and each clip side or front_back
      from its box shape.
4. **Detector** (`04_detector`): `detector_data.py`, then `train_rfdetr.py --model large` (and `train_yolo.py
   prepare` + `train` for the YOLO26 baseline). Evaluation: `detector_image_eval.py`, `detector_video_eval.py`
   and `detector_photo_eval.py` (see below).
5. **Pose** (`05_pose`):
   1. `pose_seed_frames.py` picks the frames to label, `pose_prelabel.py` pre-labels them; the labels are
      corrected in CVAT.
   2. The three pose models: `yolo_pose/pose_dataset.py` + `pose_train.py`, `tleap/` (see its README) and
      `dlc/pose_dlc_finetune.py project`, `train`, `eval`, `dump`.
   3. The comparison: `compare/pose_yolo_vs_dlc.py` and `yolo_pose/pose_map_ultralytics.py`.
   4. The chosen DLC model gives the keypoints of every clip: `dlc/pose_dlc_dataset.py`.
6. **Classifiers** (`06_classifiers`):
   - CNN on the keypoints: `cnn/reruns/cnn_prepare.py` copies `TrainC.py` etc. with this machine's paths, then
     the copies are trained; `cnn_export.py` exports TrainC for the pose pipeline.
   - BiLSTM on the keypoints: `bilstm/lstm_cv.py` (cross-validation), `lstm_cv.py --final` (test), then
     `export_lstm_weights.py` saves the final model.
   - DINOv3 on the cow crops:
     ```bash
     python 06_classifiers/dino/lameness_crops.py            # -> lameness_crops/s720
     python 06_classifiers/dino/lameness_finetune.py --crops lameness_crops/s720 --out runs/lameness_ft \
         --name dinov3_ft4_720_center_delta_advframe_video01 --epochs 15 --batch 6 --accum 4 \
         --center --delta --adv 0.1 --adv-target video --adv-at frame       # the main model
     ```
     The frozen-backbone heads: `lameness_features.py`, then `frozen_dino_train.py`.
7. **Explain** (`07_explain`): `lameness_explain.py --run RUN tests`, `summary`, `groups`, `video`, `regions`;
   `lameness_silhouette.py masks`, then `eval`; `cow_mesh_regions.py prototype` and `figures` (needs Blender);
   `cow_id_probe.py` on the frozen features.
8. **Pipeline** (`08_pipeline`): `lameness_pipeline.py test` (DINO) and `pose_pipeline.py test` (BiLSTM, or
   `--classifier cnn`); `lstm_bench.sh` and `cnn_bench.sh` are the benchmark runs.
9. **Evaluation** (`09_evaluation`): `split_predict.py` (validation predictions of a run), then
   `export_predictions.py`, `adv_table.py`, `explain_table.py`, `cdadv_numbers.py`, and in `discussion/`
   `compare.py`, `discussion_tables.py` and `table74.py`.

## Optional: side-trained models on the front/back clips (NOTE: as of 15.12.2026 12:00 this is not part of the Worksheet a table with the results is included as sideview_table.tex(downloaded it form the messenger group), if someone adds it then these files can stay, else they should be removed)

These files test the models trained on side views only on the front/back test clips. That table is not in
the report (`ws.pdf`). If it is not included in the worksheet either, they can be removed:

- `09_evaluation/discussion/frontback_table.py`: the table itself (DINO, CNN, BiLSTM)
- `09_evaluation/dino_fb_eval.sh`: side-trained DINO runs on the front/back clips (via `split_predict.py --views`)
- `06_classifiers/cnn/reruns/train_allviews_test.py`: side-trained CNN scored on all test clips
- `06_classifiers/bilstm/run_lstm_subset.py`: BiLSTM trained on a view subset and scored on all test clips

## Not included

- the videos and the final dataset and the DLC keypoints for every clip
- the weights:
  - RF-DETR Large
  - DLC pose model
  - DINO runs
  - CNN
  - BiLSTM
