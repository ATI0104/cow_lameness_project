"""Trains a YOLO26-pose model on a YOLO-pose dataset with the 18-keypoint cow skeleton
(pose_cvat.py pull output: images/train, labels/train, data.yaml).

    python pose_train.py --data DIR [--model yolo26m-pose.pt] [--holdout 6] [--epochs 300] [--name RUN]

--holdout N keeps N random images out of training and validates on them (an honest accuracy
estimate); without it, validation is on the training images (use that run for pre-labelling, as it
has seen every image). Weights are looked up in $POSE_WEIGHTS_DIR (set in cow_train.sif), then the
working directory. Output: runs/pose/<name>/ (weights/best.pt, results.csv, plots) + metrics.json.
"""
import argparse
import json
import os
import random
import shutil
from pathlib import Path

import yaml

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True)
ap.add_argument("--model", default="yolo26m-pose.pt")
ap.add_argument("--holdout", type=int, default=0)
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--patience", type=int, default=100)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--device", default="0")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--project", default="runs/pose")
ap.add_argument("--name")
a = ap.parse_args()

os.environ.setdefault("YOLO_CONFIG_DIR", f"/tmp/yolo_cfg_{os.getpid()}")
from ultralytics import YOLO  # noqa: E402

data = Path(a.data).resolve()
spec = yaml.safe_load(open(data / "data.yaml"))
name = a.name or f"{Path(a.model).stem}_{data.name}" + (f"_holdout{a.holdout}" if a.holdout else "_all")
work = Path(a.project).resolve() / f"{name}_data"
if work.exists():
    shutil.rmtree(work)
images = sorted((data / "images" / "train").glob("*.jpg"))
val = set(random.Random(a.seed).sample([p.stem for p in images], a.holdout)) if a.holdout else set()
for p in images:
    split = "val" if p.stem in val else "train"
    for kind, ext in (("images", p.suffix), ("labels", ".txt")):
        src = data / kind / "train" / (p.stem + ext)
        if src.exists():
            d = work / kind / split
            d.mkdir(parents=True, exist_ok=True)
            os.symlink(src, d / src.name)
spec.update(path=str(work), train="images/train", val="images/val" if val else "images/train")
(work / "data.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
print(len(images) - len(val), "train images,", len(val) or "same", "val images", sorted(val), flush=True)

weights = Path(os.environ.get("POSE_WEIGHTS_DIR", ".")) / a.model
model = YOLO(str(weights if weights.exists() else a.model))
model.train(data=str(work / "data.yaml"), epochs=a.epochs, patience=a.patience, imgsz=a.imgsz, batch=a.batch,
            workers=a.workers, device=a.device, seed=a.seed, project=str(Path(a.project).resolve()), name=name,
            exist_ok=True, plots=True, verbose=False)
best = YOLO(str(Path(a.project).resolve() / name / "weights" / "best.pt"))
m = best.val(data=str(work / "data.yaml"), imgsz=a.imgsz, batch=a.batch, device=a.device, plots=False, verbose=False)
res = dict(run=name, holdout=sorted(val), box_map50=m.box.map50, box_map=m.box.map, pose_map50=m.pose.map50,
           pose_map=m.pose.map)
(Path(a.project).resolve() / name / "metrics.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
