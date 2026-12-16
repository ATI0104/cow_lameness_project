"""YOLO26 cow detector on the same data as train_rfdetr.py (baseline for RF-DETR).

    python train_yolo.py prepare            ../detector_data/coco -> ../detector_data/yolo (hardlinks + labels)
    python train_yolo.py train [--model yolo26x.pt] [--imgsz 704] [--epochs 60] [--patience 10] [--batch 8] [--name x_v1]
    python train_yolo.py coco-eval WEIGHTS [--split test] [--imgsz 704]

Same images and cow-based split as RF-DETR (detector_data.py: train/valid/test). imgsz 704 = RF-DETR
Large's resolution. Output in ../runs/yolo/NAME/. coco-eval scores with pycocotools against the COCO json
of the split (the evaluator RF-DETR uses), so the numbers are comparable with its test metrics; it
writes NAME/coco_eval_<split>.json. Ultralytics' own val mAP is computed differently (101-point
interpolation, its own matching), so compare models only on coco-eval.
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COCO = ROOT / "detector_data" / "coco"
YOLO_DIR = ROOT / "detector_data" / "yolo"
SPLITS = {"train": "train", "valid": "val", "test": "test"}


def prepare(a):
    for src, dst in SPLITS.items():
        d = json.load(open(COCO / src / "_annotations.coco.json"))
        imgs = {i["id"]: i for i in d["images"]}
        boxes = {i: [] for i in imgs}
        for an in d["annotations"]:
            boxes[an["image_id"]].append(an["bbox"])
        (YOLO_DIR / "images" / dst).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / dst).mkdir(parents=True, exist_ok=True)
        for i, im in imgs.items():
            target = YOLO_DIR / "images" / dst / im["file_name"]
            if not target.exists():
                os.link(COCO / src / im["file_name"], target)
            w, h = im["width"], im["height"]
            lines = [f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"
                     for x, y, bw, bh in boxes[i]]
            (YOLO_DIR / "labels" / dst / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines) + "\n")
        print(dst, len(imgs), "images")
    (YOLO_DIR / "data.yaml").write_text(
        f"path: {YOLO_DIR}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: cow\n")


def train(a):
    from ultralytics import YOLO
    model = YOLO(str(ROOT / a.model))
    model.train(data=str(YOLO_DIR / "data.yaml"), imgsz=a.imgsz, epochs=a.epochs, patience=a.patience,
                batch=a.batch, workers=8, project=str(ROOT / "runs" / "yolo"), name=a.name, exist_ok=False,
                single_cls=True, cos_lr=True, close_mosaic=5, plots=True)


def coco_eval(a):
    from pycocotools.coco import COCO as CocoApi
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO
    src = {v: k for k, v in SPLITS.items()}.get(a.split, a.split)
    gt_path = COCO / src / "_annotations.coco.json"
    gt = CocoApi(str(gt_path))
    model = YOLO(a.weights)
    dets = []
    for img in gt.dataset["images"]:
        r = model.predict(str(COCO / src / img["file_name"]), imgsz=a.imgsz, conf=0.001, max_det=100,
                          verbose=False, half=True)[0]
        for (x1, y1, x2, y2), s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            dets.append(dict(image_id=img["id"], category_id=0, bbox=[x1, y1, x2 - x1, y2 - y1], score=s))
    ev = COCOeval(gt, gt.loadRes(dets), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    names = ["mAP_50_95", "mAP_50", "mAP_75", "mAP_small", "mAP_medium", "mAP_large",
             "mAR_1", "mAR_10", "mAR_100", "mAR_small", "mAR_medium", "mAR_large"]
    res = dict(zip(names, map(float, ev.stats)), weights=str(a.weights), split=a.split, imgsz=a.imgsz)
    out = Path(a.weights).parent.parent / f"coco_eval_{a.split}.json"
    out.write_text(json.dumps(res, indent=1))
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prepare").set_defaults(f=prepare)
    p = sp.add_parser("train")
    p.add_argument("--model", default="yolo26x.pt")
    p.add_argument("--imgsz", type=int, default=704)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--name", default="x_v1")
    p.set_defaults(f=train)
    p = sp.add_parser("coco-eval")
    p.add_argument("weights")
    p.add_argument("--split", default="test")
    p.add_argument("--imgsz", type=int, default=704)
    p.set_defaults(f=coco_eval)
    a = ap.parse_args()
    a.f(a)
