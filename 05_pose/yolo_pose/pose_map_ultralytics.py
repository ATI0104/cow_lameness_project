"""Pose mAP with Ultralytics' own scoring for every pose model on the 30 held-out test frames
(../pose_data/seed_400_test_not_for_train).

Scoring = ultralytics PoseValidator: OKS via utils.metrics.kpt_iou with sigma = 1/18 per keypoint (custom
18-point skeleton without kpt_oks_sigmas), area = 0.53 x label-box area, GT points with v > 0, greedy
BaseValidator.match_predictions at OKS 0.50:0.95, utils.metrics.ap_per_class -> P, R (max-F1 confidence),
mAP50, mAP50-95. Check first: this scorer on YOLO predictions vs model.val() on the same images.

Models:
  dlc_finetuned / superanimal_zeroshot  saved predictions (pose_data/dlc_aug_preds_test.json), top-down on the
                                        label box, one prediction per cow, score = mean keypoint confidence
  yolo_full / yolo_from_det             YOLO26x-pose on the full frame (runs/pose/train, runs/pose/det_full),
                                        all detections (conf 0.001, as val), score = box confidence
  yolo_crops_on_box                     crop-trained YOLO26x-pose top-down on the label box (+15 % margin),
                                        detection best matching the box, score = its box confidence
CPU only (30 images).    .venv/bin/python logs/pose_map_ultralytics.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, kpt_iou

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Cow Detection"))
from pose_yolo_vs_dlc import iou  # noqa: E402

PD = ROOT / "pose_data"
TEST = PD / "seed_400_test_not_for_train"
RUNS = PD / "runs" / "pose"
SIGMA = torch.ones(18) / 18
M = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))  # what match_predictions reads from the validator


def gt(img):
    w, h = Image.open(img).size
    boxes, kpts = [], []
    for line in open(TEST / "labels" / f"{img.stem}.txt"):
        g = np.array(line.split(), float)
        if len(g):
            cx, cy, bw, bh = g[1:5] * [w, h, w, h]
            boxes.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
            kpts.append(g[5:].reshape(-1, 3) * [w, h, 1])
    return np.array(boxes), np.array(kpts)


def score(preds):
    """preds: {image name: (kpts [m, 18, >=2], conf [m])} -> Ultralytics pose P, R, mAP50, mAP50-95"""
    tps, confs, n_gt = [], [], 0
    for img in sorted(TEST.glob("images/*.jpg")):
        boxes, gk = gt(img)
        n_gt += len(gk)
        pk, pc = preds.get(img.name, (np.zeros((0, 18, 3)), np.zeros(0)))
        pk, pc = np.asarray(pk, float).reshape(-1, 18, np.shape(pk)[-1] if len(pk) else 3), np.asarray(pc, float)
        if not len(pc):
            continue
        o = np.argsort(-pc)  # the validator gets detections in descending confidence
        pk, pc = pk[o], pc[o]
        area = torch.tensor((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) * 0.53, dtype=torch.float32)
        oks = kpt_iou(torch.tensor(gk, dtype=torch.float32), torch.tensor(pk[..., :2], dtype=torch.float32),
                      sigma=SIGMA, area=area)
        tps.append(BaseValidator.match_predictions(M, torch.zeros(len(pc)), torch.zeros(len(gk)), oks).numpy())
        confs.append(pc)
    tp, conf = np.concatenate(tps), np.concatenate(confs)
    r = ap_per_class(tp, conf, np.zeros(len(conf)), np.zeros(n_gt))
    p, rec, ap = r[2], r[3], r[5]
    return dict(P=round(float(p[0]), 3), R=round(float(rec[0]), 3), mAP50=round(float(ap[0, 0]), 3),
                mAP50_95=round(float(ap[0].mean()), 3), predictions=int(len(conf)), cows=int(n_gt))


def full_frame(model):
    out = {}
    for img in sorted(TEST.glob("images/*.jpg")):
        r = model.predict(str(img), conf=0.001, iou=0.7, imgsz=640, max_det=300, device="cpu", verbose=False)[0]
        out[img.name] = (r.keypoints.data.numpy(), r.boxes.conf.numpy())
    return out


def on_box(model, pad=0.15):
    out = {}
    for img in sorted(TEST.glob("images/*.jpg")):
        im = np.array(Image.open(img).convert("RGB"))[:, :, ::-1]
        H, W = im.shape[:2]
        ks, cs = [], []
        for box in gt(img)[0]:
            bw, bh = box[2] - box[0], box[3] - box[1]
            x0, y0 = max(0, int(box[0] - pad * bw)), max(0, int(box[1] - pad * bh))
            x1, y1 = min(W, int(box[2] + pad * bw)), min(H, int(box[3] + pad * bh))
            r = model.predict(np.ascontiguousarray(im[y0:y1, x0:x1]), conf=0.001, imgsz=640, device="cpu",
                              verbose=False)[0]
            if r.keypoints is None or not len(r.boxes):
                continue
            yb = r.boxes.xyxy.numpy() + [x0, y0, x0, y0]
            i = max(range(len(yb)), key=lambda i: iou(box, yb[i]))
            k = r.keypoints.data.numpy()[i].copy()
            k[:, :2] += [x0, y0]
            ks.append(k)
            cs.append(float(r.boxes.conf[i]))
        out[img.name] = (np.array(ks), np.array(cs))
    return out


def main():
    res = {}
    yaml = Path("/tmp/claude-1000/s/637039666932/scratchpad/pose_test.yaml")
    yaml.parent.mkdir(parents=True, exist_ok=True)
    yaml.write_text((PD / "pose_v1" / "data.yaml").read_text().replace(str(PD / "pose_v1"), str(TEST))
                    .replace("train: images/train", "train: images").replace("val: images/val", "val: images"))
    full = {"yolo_full": RUNS / "train", "yolo_from_det": RUNS / "det_full"}
    for name, d in full.items():
        m = YOLO(d / "weights" / "best.pt")
        v = m.val(data=str(yaml), imgsz=640, batch=1, conf=0.001, iou=0.7, device="cpu", plots=False,
                  verbose=False, project="/tmp/claude-1000/s/637039666932/scratchpad", name=f"val_{name}")
        res[name] = score(full_frame(m))
        res[name]["model_val"] = dict(P=round(float(v.pose.mp), 3), R=round(float(v.pose.mr), 3),
                                      mAP50=round(float(v.pose.map50), 3), mAP50_95=round(float(v.pose.map), 3))
        print(name, res[name], flush=True)
    res["yolo_crops_on_box"] = score(on_box(YOLO(RUNS / "runs" / "pose" / "crops_x" / "weights" / "best.pt")))
    print("yolo_crops_on_box", res["yolo_crops_on_box"], flush=True)
    dlc = json.loads((PD / "dlc_aug_preds_test.json").read_text())
    for name, key in (("dlc_finetuned", "finetuned"), ("superanimal_zeroshot", "superanimal")):
        preds = {}
        for f, recs in dlc.items():
            k = np.array([r[key] for r in recs], float)
            preds[Path(f).name] = (k, k[:, :, 2].mean(1))
        res[name] = score(preds)
        print(name, res[name], flush=True)
    out = PD / "pose_map_ultralytics_test.json"
    out.write_text(json.dumps(res, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
