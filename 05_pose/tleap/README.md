# T-LEAP training scripts (cow pose, 18 keypoints)

Runs of 26 Nov 2026. Code only: no images, labels, weights or SLU-derived files are included.
Protocol (splits, selection rule, metrics) was fixed on 19 Nov 2026 before any run.

## What is here

| File | Purpose |
|---|---|
| `tleap_lib.py` | Shared code: dataset, crop/letterbox, augmentation, heatmaps, masked loss inputs, prediction and metrics. Imports the T-LEAP network from the original repo. |
| `train_static.py` | Trains the static model (seq_length 1). Runs 1 to 4. |
| `tleap_seq.py` | Dataset for the temporal model (frames before the labelled one). |
| `train_seq.py` | Trains the temporal model (3D convolutions). Run 5. |
| `prep_frames.py` | Cuts the earlier frames for the temporal model from the clips into a local cache. |
| `check_crops.py` | Matches each labelled SLU frame to its clip frame (makes `crops.csv`, needed by `prep_frames.py`). |
| `eval_run.py` | Per-keypoint, per-view, per-camera evaluation and overlays. Held-out split can be run once per run folder. |

## Requirements

- Python 3.12, a CUDA GPU (8 GB was enough; add `--amp` if memory runs out), `torch`, `opencv-python`, `numpy`, `pandas`.
- The T-LEAP network code from `hrussel/t-leap` (Russello et al., Apache-2.0). Clone it and pass the folder with `--repo`; the scripts only import `models/tleap.py` from it. Data loading, loss masking and evaluation are our own.
- The labelled pose data: `pose_v1` (train and val, YOLO-pose labels plus `metadata.csv`) and the held-out folder (only its `metadata.csv` is read during training, to know which cows are held out). These are not included.

## Paths to change

Defaults are hard-coded for the Windows laptop the runs were made on. Override with arguments or edit the defaults:

- `--train-root` (default `C:\tleap\raw\pose_v1`), `--test-root` (default `C:\tleap\raw_test\seed_400_test_not_for_train`), `--repo` (default `C:\tleap\repo`), `--out` (default `C:\tleap\runs\...`).
- `train_seq.py --cache` and `prep_frames.py --cache` (default `C:\tleap\seqcache`); `prep_frames.py --dataset` (default `X:\cow_lameness_dataset`) and `--crops`; `check_crops.py --dataset` and `--out` (default `C:\tleap\clipcheck`).

## Commands used (all seed 0; each run folder saves `run_config.json` with the exact arguments)

```
python train_static.py                         # Run 1: full frame, depth 4
python train_static.py --flip                  # Run 2: + horizontal flip (left/right swapped)
python train_static.py --crop                  # Run 3: cow crop (box x 1.25)
python train_static.py --crop --depth 5        # Run 4: + depth 5 (final T-LEAP run)

python check_crops.py                          # once: labelled frame -> clip frame
python prep_frames.py                          # once: earlier frames for the temporal model
python train_seq.py --epochs 60                # Run 5: 3 frames, stride 2, crop (default); interrupted at epoch 41

python eval_run.py --run <run folder> --split val_sel      # diagnosis, any number of times
python eval_run.py --run <run folder> --split val_other
python eval_run.py --run <run folder> --split heldout --final   # ONCE per run folder (writes heldout_done.txt)
```

## Protocol rules built into the code

- Train and validation split by cow. Two training images with two labelled cows are dropped (`DROP_STEMS`), and the loader asserts one cow per label file.
- The best epoch is the one with the lowest mean normalised error (distance divided by the cow box diagonal) on `val_sel`, the 42 validation images from cows not in the held-out set. `val_other` (35 images) is only logged.
- Metrics: normalised error (keypoint distance divided by the cow box diagonal), PCK at 5% and 10% of that diagonal, mean pixel error in original full-frame pixels. Only keypoints with visibility > 0 are scored, and n is always reported. PCKh (head-length normalisation of the T-LEAP paper) is not used because head length collapses in front and rear views.
- A run counts as an improvement on a baseline only if `val_sel` normalised error falls by more than 0.01 and `val_other` moves in the same direction; otherwise it is reported as no clear gain.
- Training never touches the held-out images. `eval_run.py --split heldout` needs `--final`, uses `best.pt` only, and refuses a second run.

## Data use

The frame cache and crops file are processed SLU data. Keep them local and delete them with the rest of the data after the exam (see the data use agreement). Do not share overlays or images made from SLU frames without checking with Rikke Gade or Marie Rhodin.
