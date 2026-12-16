"""
Cow detectors on a labelled photo set from elsewhere (generalisation check), e.g. the colleague's 39 pose photos
(../pose_data/seed_v2: another farm, phone, mostly rear views).

    ../.venv-rfdetr/bin/python detector_photo_eval.py predict rfdetr ../runs/rfdetr/large_v1/checkpoint_best_total.pth --name rfdetr_large_v1
    ../.venv/bin/python        detector_photo_eval.py predict yolo ../runs/yolo/x_v1/weights/best.pt --name yolo_x_v1
    ../.venv/bin/python        detector_photo_eval.py predict yolo-coco ../yolo26x.pt --name yolo26x_coco
    ../.venv/bin/python        detector_photo_eval.py score NAME... [--sheet]

Ground truth = the boxes of a YOLO(-pose) label folder (--data, default seed_v2). Pictures are EXIF-rotated and
scaled to long side 1024 like the detector training images. yolo-coco = pretrained YOLO26x, COCO class 19 only.
CAUTION for seed_v2: its boxes came from pretrained YOLO26x detections (grown to cover the keypoints, checked by
eye), so they favour yolo26x_coco and the "full cow" box is that model's idea of it. Cows without keypoints
(background cows) are not labelled at all: extra boxes on them count as false positives.
Output: ../runs/photo_eval/<data>/<name>.json, score.csv, sheet.jpg.
"""

import argparse
import csv
import json
import sys
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
SHEET_COLORS = [(0, 0, 255), (255, 128, 0), (0, 200, 255), (255, 0, 255)]  # BGR per model on the sheet


def load_set(data) -> list[tuple]:
    """Loads the photos (EXIF-rotated, long side 1024) and their label boxes.

    Args:
        data: folder with images/<subfolder>/*.jpg and labels/<subfolder>/*.txt

    Returns:
        list[tuple]: (image path, RGB array, [x1, y1, x2, y2] boxes in pixels of the scaled image) per photo
    """
    items = []
    for image_path in sorted(Path(data).glob("images/*/*.jpg")):
        image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        width, height = image.size
        scale = 1024 / max(width, height)
        image = image.resize((round(width * scale), round(height * scale)), Image.BILINEAR)

        boxes = []
        with open(Path(data) / "labels" / image_path.parent.name / (image_path.stem + ".txt")) as file:
            for line in file:
                values = line.split()
                if values:
                    # class, box centre and size, normalised
                    center_x, center_y, box_width, box_height = (float(value) for value in values[1:5])
                    boxes.append([(center_x - box_width / 2) * image.width, (center_y - box_height / 2) * image.height,
                                  (center_x + box_width / 2) * image.width, (center_y + box_height / 2) * image.height])
        items.append((image_path, np.asarray(image), boxes))
    return items


def out_dir(data) -> Path:
    """Output folder of a photo set (created if needed)."""
    folder = ROOT / "runs" / "photo_eval" / Path(data).name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def predict(args: argparse.Namespace):
    """Runs a detector on every photo and saves the detections with the ground truth as <name>.json."""
    items = load_set(args.data)
    if args.kind == "yolo-coco":
        from ultralytics import YOLO

        model = YOLO(args.weights)

        def run(frames):
            # COCO class 19 = cow; YOLO wants BGR
            results = model.predict([frame[:, :, ::-1] for frame in frames], imgsz=1024, conf=0.001, classes=[19],
                                    max_det=10, device=args.device, verbose=False)
            return [(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()) for result in results]
    else:
        from detector_video_eval import load_detector

        run = load_detector(args.kind, args.weights, args.device)

    results = []
    for image_path, image, boxes in items:
        detected_boxes, confidences = run([image])[0]
        results.append(dict(file=image_path.name, w=image.shape[1], h=image.shape[0], gt=boxes,
                            dets=[[*map(float, box), float(confidence)] for box, confidence in zip(detected_boxes, confidences)]))
    (out_dir(args.data) / f"{args.name}.json").write_text(json.dumps(results))
    print(len(results), "images ->", out_dir(args.data) / f"{args.name}.json")


def iou(box_a, box_b) -> float:
    """IoU of two boxes [x1, y1, x2, y2]."""
    intersection = (max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
                    * max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])))
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return intersection / (area_a + area_b - intersection)


def score_model(results: list[dict], conf: float) -> dict:
    """COCO mAP, recall at IoU 0.5 / 0.75, mean best IoU and extra boxes (>= conf) of one model.

    Args:
        results (list[dict]): the model's <name>.json (per photo: gt boxes and detections)
        conf (float): threshold for the recall and the extra boxes

    Returns:
        dict: the scores (without model and conf)
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ground_truth = dict(images=[], annotations=[], categories=[dict(id=0, name="cow")])
    detections = []
    best_iou = []
    extra = 0
    num_cows = 0
    for index, result in enumerate(results):
        ground_truth["images"].append(dict(id=index, width=result["w"], height=result["h"], file_name=result["file"]))
        for box in result["gt"]:
            ground_truth["annotations"].append(dict(id=len(ground_truth["annotations"]), image_id=index, category_id=0,
                                                    iscrowd=0, bbox=[box[0], box[1], box[2] - box[0], box[3] - box[1]],
                                                    area=(box[2] - box[0]) * (box[3] - box[1])))
        for *box, confidence in result["dets"]:
            detections.append(dict(image_id=index, category_id=0, bbox=[box[0], box[1], box[2] - box[0], box[3] - box[1]],
                                   score=confidence))

        # each labelled cow: its best detection >= conf; detections matched to no cow are extra boxes
        confident = [detection[:4] for detection in result["dets"] if detection[4] >= conf]
        used = set()
        for box in result["gt"]:
            num_cows += 1
            ious = [iou(box, detection) for detection in confident]
            if ious:
                best = int(np.argmax(ious))
                best_iou.append(ious[best])
                if ious[best] >= 0.5:
                    used.add(best)
            else:
                best_iou.append(0.0)
        extra += len(confident) - len(used)

    coco = COCO()
    coco.dataset = ground_truth
    coco.createIndex()
    if detections:
        loaded = coco.loadRes(detections)
    else:
        loaded = COCO()
    evaluation = COCOeval(coco, loaded, "bbox")
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()

    best_iou = np.array(best_iou)
    return dict(images=len(results), cows=num_cows, mAP50_95=round(evaluation.stats[0], 3),
                mAP50=round(evaluation.stats[1], 3), mAP75=round(evaluation.stats[2], 3),
                recall50=round(float(np.mean(best_iou >= .5)), 3), recall75=round(float(np.mean(best_iou >= .75)), 3),
                mean_best_iou=round(float(best_iou.mean()), 3), extra_boxes=extra)


def score(args: argparse.Namespace):
    """Scores every NAME, writes score.csv and optionally the contact sheet."""
    folder = out_dir(args.data)
    rows = []
    for name in args.names:
        with open(folder / f"{name}.json") as file:
            results = json.load(file)
        rows.append(dict(model=name, **score_model(results, args.conf), conf=args.conf))

    with open(folder / "score.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    if args.sheet:
        sheet(args, folder)


def sheet(args: argparse.Namespace, folder: Path):
    """Contact sheet: every photo with the ground truth (green) and each model's boxes >= conf."""
    import cv2

    results = {}
    for name in args.names:
        with open(folder / f"{name}.json") as file:
            results[name] = json.load(file)
    images = {image_path.name: image for image_path, image, _ in load_set(args.data)}

    tiles = []
    for index, result in enumerate(results[args.names[0]]):
        image = cv2.cvtColor(images[result["file"]], cv2.COLOR_RGB2BGR).copy()
        for box in result["gt"]:
            cv2.rectangle(image, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 6)
        for color, name in zip(SHEET_COLORS, args.names):
            for *box, confidence in results[name][index]["dets"]:
                if confidence >= args.conf:
                    cv2.rectangle(image, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 3)
        # 320 px wide tiles, cut or padded to 320 px high
        tile = cv2.resize(image, (320, int(320 * image.shape[0] / image.shape[1])))[:320]
        tile = cv2.copyMakeBorder(tile, 0, 320 - tile.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(tile, result["file"][:24], (4, 16), 0, .45, (255, 255, 255), 1)
        tiles.append(tile)

    # 8 tiles per row
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[first:first + 8]) for first in range(0, len(tiles), 8)]
    cv2.imwrite(str(folder / "sheet.jpg"), np.vstack(rows))
    print("sheet:", folder / "sheet.jpg", "green = GT,", ", ".join(f"{name} = BGR{color}" for name, color in zip(args.names, SHEET_COLORS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data", default=str(ROOT / "pose_data" / "seed_v2"))
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("kind", choices=["rfdetr", "yolo", "yolo-coco", "rfdetr-coco"])
    predict_parser.add_argument("weights")
    predict_parser.add_argument("--name", required=True)
    predict_parser.add_argument("--device", default="cuda")
    predict_parser.set_defaults(f=predict)
    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("names", nargs="+")
    score_parser.add_argument("--conf", type=float, default=0.5, help="threshold for recall/extra boxes/sheet")
    score_parser.add_argument("--sheet", action="store_true")
    score_parser.set_defaults(f=score)
    args = parser.parse_args()
    args.f(args)
