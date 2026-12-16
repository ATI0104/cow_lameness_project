"""
YOLO26-pose vs fine-tuned DLC HRNet on the 30 held-out frames (../pose_data/seed_400_test_not_for_train).

    .venv/bin/python "Cow Detection/pose_yolo_vs_dlc.py" [--yolo W] [--dlc JSON]

Three models:
    dlc        top-down on the label boxes (pose_dlc_finetune.py --project ... dump -> JSON)
    yolo       YOLO finds the cows itself: each labelled cow takes the YOLO detection with the highest IoU
               (>= --min-iou); a cow without such a detection counts every labelled point as wrong (error 1.0)
    yolo_box   YOLO top-down on the label box like DLC (yolo_on_box: crop with a --pad margin, the detection
               best matching the box)
Metric as pose_dlc_finetune.py eval: error / sqrt(label box area) over the labelled points (v > 0), PCK@0.1 and
@0.15, per point, per view / camera / source and per cow.
"""

import argparse
import csv
import json
import time
import numpy as np
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
PD = ROOT / "pose_data"
NAMES = ["nose", "eye", "head", "neck", "back_front", "back_mid", "back_rear", "tail", "elbow",
         "front_left_knee", "front_left_hoof", "front_right_knee", "front_right_hoof",
         "rear_right_knee", "rear_right_hoof", "rear_thigh", "rear_left_knee", "rear_left_hoof"]
MODELS = ("dlc", "yolo", "yolo_box")


def iou(box_a, box_b) -> float:
    """IoU of two boxes [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return intersection / (area_a + area_b - intersection)


def yolo_on_box(yolo, bgr: np.ndarray, box, pad: float = 0.15, conf: float = 0.05) -> np.ndarray | None:
    """YOLO-pose top-down on a given box.

    Args:
        yolo: the YOLO pose model
        bgr (np.ndarray): the image
        box: [x1, y1, x2, y2] label box
        pad (float): crop margin as a fraction of the box size
        conf (float): detection threshold

    Returns:
        np.ndarray | None: (18, 3) keypoints in image pixels of the detection with the highest IoU to the box;
            None if nothing is detected
    """
    height, width = bgr.shape[:2]
    box_width = box[2] - box[0]
    box_height = box[3] - box[1]
    crop_x1 = max(0, int(box[0] - pad * box_width))
    crop_y1 = max(0, int(box[1] - pad * box_height))
    crop_x2 = min(width, int(box[2] + pad * box_width))
    crop_y2 = min(height, int(box[3] + pad * box_height))

    result = yolo.predict(np.ascontiguousarray(bgr[crop_y1:crop_y2, crop_x1:crop_x2]), conf=conf, verbose=False)[0]
    if result.keypoints is None or not len(result.boxes):
        return None
    # back to image pixels
    detected_boxes = result.boxes.xyxy.cpu().numpy() + [crop_x1, crop_y1, crop_x1, crop_y1]
    best = max(range(len(detected_boxes)), key=lambda index: iou(box, detected_boxes[index]))
    keypoints = result.keypoints.data.cpu().numpy()[best].copy()
    keypoints[:, :2] += [crop_x1, crop_y1]
    return keypoints


def mean(values) -> float:
    """Mean, nan for an empty list."""
    if len(values):
        return float(np.mean(values))
    return float("nan")


def point_errors(args: argparse.Namespace) -> tuple[list[dict], list[float], list[float]]:
    """Runs the models on every test image and collects the normalised error of every labelled point.

    Returns:
        tuple: (one row per model x labelled point, YOLO time per frame, IoU of the best YOLO box per cow)
    """
    from ultralytics import YOLO

    yolo = YOLO(args.yolo)
    dlc = json.loads(Path(args.dlc).read_text())
    source = Path(args.dir)
    with open(source / "metadata.csv") as file:
        meta = {row["file"]: row for row in csv.DictReader(file)}

    rows = []
    times = []
    ious = []
    for image_path in sorted(source.glob("images/**/*.jpg")):
        pil_image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        width, height = pil_image.size
        bgr = np.array(pil_image)[:, :, ::-1].copy()

        # warm-up before the first timed frame
        if not times:
            yolo.predict(bgr, conf=args.conf, verbose=False)
        start = time.perf_counter()
        result = yolo.predict(bgr, conf=args.conf, verbose=False)[0]
        times.append(time.perf_counter() - start)
        yolo_boxes = result.boxes.xyxy.cpu().numpy()
        if result.keypoints is not None:
            yolo_keypoints = result.keypoints.data.cpu().numpy()
        else:
            yolo_keypoints = np.zeros((0, 18, 3))

        label_path = next(source.glob(f"labels/**/{image_path.stem}.txt"))
        dlc_records = dlc[str(image_path.resolve().relative_to(ROOT))]
        with open(label_path) as file:
            label_lines = [line for line in file if line.strip()]

        for cow, line in enumerate(label_lines):
            # YOLO pose label: class, box centre and size, then (x, y, visibility) per point, normalised
            values = np.array(line.split(), float)
            center_x, center_y, box_width, box_height = values[1:5] * [width, height, width, height]
            box = [center_x - box_width / 2, center_y - box_height / 2, center_x + box_width / 2, center_y + box_height / 2]
            label_keypoints = values[5:].reshape(-1, 3) * [width, height, 1]
            scale = np.sqrt(box_width * box_height)
            labelled = label_keypoints[:, 2] > 0

            preds = {"dlc": np.array(dlc_records[cow]["finetuned"])[:, :2]}
            best = max(range(len(yolo_boxes)), key=lambda index: iou(box, yolo_boxes[index]), default=None)
            if best is not None:
                best_iou = iou(box, yolo_boxes[best])
            else:
                best_iou = 0.0
            ious.append(best_iou)
            if best_iou >= args.min_iou:
                preds["yolo"] = yolo_keypoints[best, :, :2]
            else:
                preds["yolo"] = np.full((18, 2), np.nan)
            box_keypoints = yolo_on_box(yolo, bgr, box, args.pad, args.conf)
            if box_keypoints is not None:
                preds["yolo_box"] = box_keypoints[:, :2]
            else:
                preds["yolo_box"] = np.full((18, 2), np.nan)

            image_meta = meta[image_path.name]
            for model, keypoints in preds.items():
                errors = np.linalg.norm(keypoints - label_keypoints[:, :2], axis=1) / scale
                # a missing point counts as wrong
                errors = np.where(np.isnan(errors), 1.0, errors)
                for point in np.flatnonzero(labelled):
                    rows.append(dict(model=model, img=image_path.name, cow=cow, point=NAMES[point], err=errors[point],
                                     view=image_meta["view"], camera=image_meta["camera"], source=image_meta["source"]))
    return rows, times, ious


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--yolo", default=str(PD / "runs/pose/train/weights/best.pt"))
    parser.add_argument("--dlc", default=str(PD / "dlc_aug_preds_test.json"))
    parser.add_argument("--dir", default=str(PD / "seed_400_test_not_for_train"))
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--min-iou", type=float, default=0.5)
    parser.add_argument("--pad", type=float, default=0.15, help="yolo_box: crop margin, fraction of the box size")
    args = parser.parse_args()

    rows, times, ious = point_errors(args)

    # PCK@0.1 per cow: (model, image, cow) -> errors
    errors_of_cow = defaultdict(list)
    for row in rows:
        errors_of_cow[row["model"], row["img"], row["cow"]].append(row["err"])
    info = {(row["img"], row["cow"]): row for row in rows}
    cows = []
    for key, errors in errors_of_cow.items():
        cow_info = {group: info[key[1:]][group] for group in ("view", "camera", "source")}
        cows.append(dict(model=key[0], p10=mean(np.array(errors) < .1), **cow_info))

    num_detected = sum(value >= args.min_iou for value in ious)
    print(f"YOLO: {num_detected}/{len(ious)} cows detected (IoU >= {args.min_iou}), "
          f"mean IoU {np.mean(ious):.3f}, {np.mean(times) * 1000:.0f} ms/frame (incl. detection)")

    print("\nper point: PCK@0.1 (median error)")
    for name in NAMES:
        line = f"  {name:17s}"
        for model in MODELS:
            errors = np.array([row["err"] for row in rows if row["model"] == model and row["point"] == name])
            line += f"  {model} {mean(errors < .1):4.0%} ({np.median(errors):.3f})"
        print(line)

    print("\nsummary")
    for model in MODELS:
        errors = np.array([row["err"] for row in rows if row["model"] == model])
        cow_pck = np.array([cow["p10"] for cow in cows if cow["model"] == model])
        print(f"  {model:8s} PCK@0.1 {mean(errors < .1):.1%}  @0.15 {mean(errors < .15):.1%}  median {np.median(errors):.3f}  "
              f"cows >=90% {mean(cow_pck >= .9):.0%}  >=80% {mean(cow_pck >= .8):.0%}")

    print("\nmean per-cow PCK@0.1 by group")
    for group in ("view", "camera", "source"):
        for value in sorted({cow[group] for cow in cows}):
            pck = {model: [cow["p10"] for cow in cows if cow["model"] == model and cow[group] == value] for model in MODELS}
            print(f"  {value:11s}" + "".join(f"  {model} {mean(pck[model]):.1%}" for model in MODELS) + f"  n={len(pck['dlc'])}")
