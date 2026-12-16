"""Standalone inference with the fine-tuned DLC cow pose model (18 keypoints, top-down HRNet-w32).

The model is top-down: it needs one box per cow per frame (x1, y1, x2, y2 in pixels). It does not find the
cow itself. In the project the boxes came from RF-DETR.

video: VIDEO + a CSV with one row per frame (columns x1, y1, x2, y2; optional column `frame` = 0-based frame
       index, otherwise row i = frame i). Frames without a box get NaN.
       -> NPY float32 (frames, 18, 3) = x, y (video pixels), confidence (0-1; < ~0.3 unreliable)
       --render OUT.mp4 draws the skeleton (points below --min-conf are left out).
image: one picture + one box -> prints the 18 points, --out JSON optional, --render OUT.jpg optional.

    python scripts/predict.py video clip.mp4 --boxes clip.csv --out clip.npy [--render clip_pose.mp4]
    python scripts/predict.py image cow.jpg --box 100 50 900 700 [--render cow_pose.jpg]
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "fine_tuned"  # snapshot-best-*.pt + pytorch_config.yaml
NAMES = ["nose", "eye", "head", "neck", "back_front", "back_mid", "back_rear", "tail", "elbow",
         "front_left_knee", "front_left_hoof", "front_right_knee", "front_right_hoof",
         "rear_right_knee", "rear_right_hoof", "rear_thigh", "rear_left_knee", "rear_left_hoof"]
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (4, 8), (8, 9), (9, 10), (8, 11), (11, 12),
         (6, 15), (15, 16), (16, 17), (15, 13), (13, 14)]
LEFT, RIGHT = {9, 10, 16, 17}, {11, 12, 13, 14}  # the cow's own left / right legs


def runner(model_dir, device, batch):
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
    d = Path(model_dir)
    snap = sorted(d.glob("snapshot-best-*.pt"))[-1]
    cfg = yaml.safe_load(open(d / "pytorch_config.yaml"))
    cfg["device"] = device
    print("snapshot:", snap.name, flush=True)
    return get_pose_inference_runner(model_config=cfg, snapshot_path=str(snap), batch_size=batch,
                                     device=device, max_individuals=1)


def predict(run, frames_rgb, boxes):
    """frames_rgb: list of HxWx3 uint8 RGB, boxes: list of [x1, y1, x2, y2] -> (n, 18, 3)"""
    inp = [(np.ascontiguousarray(f), {"bboxes": np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]]], float)})
           for f, b in zip(frames_rgb, boxes)]
    return np.stack([np.asarray(p["bodyparts"][0], np.float32)[:, :3] for p in run.inference(inp)])


def draw(im_bgr, kp, min_conf, box=None):
    s = max(2, int(round(max(im_bgr.shape[:2]) / 400)))
    if box is not None:
        cv2.rectangle(im_bgr, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), max(1, s // 2))
    ok = np.isfinite(kp[:, 0]) & (kp[:, 2] >= min_conf)
    col = lambda j: (255, 255, 0) if j in LEFT else (0, 140, 255) if j in RIGHT else (255, 255, 255)  # BGR
    for i, j in EDGES:
        if ok[i] and ok[j]:
            cv2.line(im_bgr, tuple(int(v) for v in kp[i, :2]), tuple(int(v) for v in kp[j, :2]),
                     col(j), s, cv2.LINE_AA)
    for j in np.flatnonzero(ok):
        cv2.circle(im_bgr, tuple(int(v) for v in kp[j, :2]), s + 2, col(j), -1, cv2.LINE_AA)
    return im_bgr


def read_boxes(path):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for i, r in enumerate(rows):
        f = int(r["frame"]) if "frame" in r and r["frame"] != "" else i
        if all(r.get(k, "") not in ("", "nan", "NaN") for k in ("x1", "y1", "x2", "y2")):
            out[f] = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
    return out


def video_cmd(a):
    boxes = read_boxes(a.boxes)
    run = runner(a.model, a.device, a.batch)
    cap = cv2.VideoCapture(a.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    res = np.full((n, 18, 3), np.nan, np.float32)
    writer = cv2.VideoWriter(a.render, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if a.render else None
    i, buf = 0, []

    def flush(buf):
        idx = [k for k, _ in buf if k in boxes]
        if idx:
            res[idx] = predict(run, [f[:, :, ::-1] for k, f in buf if k in boxes], [boxes[k] for k in idx])
        if writer:
            for k, f in buf:
                writer.write(draw(f, res[k], a.min_conf, boxes.get(k)))

    while True:
        ok, im = cap.read()
        if not ok:
            break
        if i >= len(res):  # frame count in the header can be short
            res = np.concatenate([res, np.full((1, 18, 3), np.nan, np.float32)])
        buf.append((i, im))
        i += 1
        if len(buf) == a.batch:
            flush(buf)
            buf = []
    if buf:
        flush(buf)
    res = res[:i]
    if writer:
        writer.release()
    out = a.out or str(Path(a.video).with_suffix(".keypoints.npy"))
    np.save(out, res)
    print(f"{i} frames, {len(boxes)} boxes -> {out}" + (f", {a.render}" if a.render else ""))


def image_cmd(a):
    run = runner(a.model, a.device, 1)
    im = cv2.imread(a.image)
    kp = predict(run, [im[:, :, ::-1]], [a.box])[0]
    for n, (x, y, c) in zip(NAMES, kp):
        print(f"{n:17s} {x:8.1f} {y:8.1f}  conf {c:.2f}")
    if a.out:
        json.dump({n: [float(v) for v in k] for n, k in zip(NAMES, kp)}, open(a.out, "w"), indent=1)
    if a.render:
        cv2.imwrite(a.render, draw(im.copy(), kp, a.min_conf, a.box))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MODEL), help="folder with snapshot-best-*.pt and pytorch_config.yaml")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-conf", type=float, default=0.3, help="--render: points below are not drawn")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("video")
    p.add_argument("video")
    p.add_argument("--boxes", required=True, help="CSV with x1,y1,x2,y2 (+ optional frame) per frame")
    p.add_argument("--out", help="NPY output (default: VIDEO.keypoints.npy)")
    p.add_argument("--render", help="MP4 with the skeleton drawn")
    p.add_argument("--batch", type=int, default=64)
    p.set_defaults(f=video_cmd)
    p = sp.add_parser("image")
    p.add_argument("image")
    p.add_argument("--box", type=float, nargs=4, required=True, metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--out", help="JSON output")
    p.add_argument("--render", help="picture with the skeleton drawn")
    p.set_defaults(f=image_cmd)
    a = ap.parse_args()
    a.f(a)
