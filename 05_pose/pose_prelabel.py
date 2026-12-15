"""Pre-labels the 18-keypoint cow skeleton with DeepLabCut's SuperAnimal-Quadruped (zero-shot).

SuperAnimal's own detector misses about a third of our cows (black-and-white, blurred), so the pose
model is run top-down on boxes we already have: the dataset box (frames.csv from pose_seed_frames.py)
or the box in a YOLO-pose label file. Its 39 keypoints are mapped onto our 18 (MAP below, fitted on
the colleague's 39 photos: median error 2-5% of the box size for every point; SuperAnimal's left/right
is the animal's own, like ours). Points below --pcutoff are written as v=0 (outside) with their guessed
position kept, so they don't show in CVAT and are switched on (outside off) only where really visible.
Ultralytics ignores the position of v=0 points, so the files are valid YOLO-pose labels.

Runs in its own venv ../.venv-dlc (deeplabcut[modelzoo] 3.0.0rc13, CPU torch is enough: ~1 s/image).

    ../.venv-dlc/bin/python pose_prelabel.py predict SEED_DIR [--pcutoff 0.3] [--device cpu]
        SEED_DIR from pose_seed_frames.py (images/<split>/*.jpg + frames.csv); writes labels/<split>/*.txt,
        data.yaml and preview/ (keypoints drawn), ready for: python pose_cvat.py push SEED_DIR
    ../.venv-dlc/bin/python pose_prelabel.py eval YOLO_DIR [--device cpu]
        error of the mapped SuperAnimal points vs labelled keypoints (boxes from the labels)
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps

NAMES = ["nose", "eye", "head", "neck", "back_front", "back_mid", "back_rear", "tail", "elbow",
         "front_left_knee", "front_left_hoof", "front_right_knee", "front_right_hoof",
         "rear_right_knee", "rear_right_hoof", "rear_thigh", "rear_left_knee", "rear_left_hoof"]
FLIP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 9, 10, 16, 17, 15, 13, 14]
# our point = SuperAnimal point | ("best", a, b): the more confident one (side facing the camera) |
# ("mix", (a, wa), (b, wb)): weighted mean (confidence = the lower one)
MAP = {
    "nose": "nose",
    "eye": ("best", "right_eye", "left_eye"),
    "head": ("mix", ("right_earbase", .5), ("left_earbase", .5)),
    "neck": "neck_end",
    "back_front": ("mix", ("back_base", .5), ("back_middle", .5)),
    "back_mid": "back_middle",
    "back_rear": ("mix", ("back_middle", .6), ("back_end", .4)),
    "tail": "tail_base",
    "elbow": ("best", "front_left_thai", "front_right_thai"),
    "front_left_knee": "front_left_knee", "front_left_hoof": "front_left_paw",
    "front_right_knee": "front_right_knee", "front_right_hoof": "front_right_paw",
    "rear_right_knee": "back_right_knee", "rear_right_hoof": "back_right_paw",
    "rear_thigh": ("best", "back_left_thai", "back_right_thai"),
    "rear_left_knee": "back_left_knee", "rear_left_hoof": "back_left_paw",
}
SUPERANIMAL, MODEL = "superanimal_quadruped", "hrnet_w32"


def load_runner(device):
    from deeplabcut.pose_estimation_pytorch import modelzoo
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
    from deeplabcut.pose_estimation_pytorch.modelzoo.utils import update_config
    cfg = modelzoo.load_super_animal_config(super_animal=SUPERANIMAL, model_name=MODEL,
                                            detector_name="fasterrcnn_resnet50_fpn_v2")
    cfg = update_config(cfg, 1, device)
    cfg["metadata"]["individuals"] = ["animal0"]
    snap = modelzoo.get_super_animal_snapshot_path(dataset=SUPERANIMAL, model_name=MODEL)
    runner = get_pose_inference_runner(model_config=cfg, snapshot_path=snap, device=device, max_individuals=1)
    return runner, cfg["metadata"]["bodyparts"]


def map_points(kp, bodyparts):
    """kp: (39, 3) x, y, conf -> (18, 3)"""
    i = {n: k for k, n in enumerate(bodyparts)}
    out = np.zeros((len(NAMES), 3))
    for k, n in enumerate(NAMES):
        m = MAP[n]
        if isinstance(m, str):
            out[k] = kp[i[m]]
        elif m[0] == "best":
            a, b = kp[i[m[1]]], kp[i[m[2]]]
            out[k] = a if a[2] >= b[2] else b
        else:
            ps = [(kp[i[p]], w) for p, w in m[1:]]
            out[k, :2] = sum(p[:2] * w for p, w in ps)
            out[k, 2] = min(p[2] for p, _ in ps)
    return out


def predict_one(runner, bodyparts, img_path, box_xyxy):
    im = np.array(ImageOps.exif_transpose(Image.open(img_path)).convert("RGB"))
    x1, y1, x2, y2 = box_xyxy
    pred = runner.inference([(im, {"bboxes": np.array([[x1, y1, x2 - x1, y2 - y1]], float)})])[0]
    return map_points(np.asarray(pred["bodyparts"])[0], bodyparts), im


def yolo_line(box, k, w, h, pcutoff):
    x1, y1, x2, y2 = box
    vals = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
    for x, y, c in k:
        inside = 0 <= x < w and 0 <= y < h
        # below pcutoff: v=0 (outside), but the guessed position is kept, so in CVAT a hidden-but-
        # guessed point is switched on with one click instead of dragged from the box centre
        vals += [x / w, y / h, 2 if c >= pcutoff else 0] if inside else [0, 0, 0]
    return "0 " + " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in vals)


def draw(im, k, pcutoff):
    im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    r = max(3, im.shape[1] // 300)
    for j, (x, y, c) in enumerate(k):
        if c < pcutoff:
            continue
        col = (0, 0, 255) if "left" in NAMES[j] else (255, 0, 0) if "right" in NAMES[j] else (0, 255, 255)
        cv2.circle(im, (int(x), int(y)), r, col, -1)
        cv2.putText(im, str(j), (int(x) + r, int(y) - r), 0, r / 6, col, max(1, r // 3))
    return im


def predict(a):
    root = Path(a.dir)
    rows = list(csv.DictReader(open(root / "frames.csv")))
    runner, bodyparts = load_runner(a.device)
    (root / "preview").mkdir(exist_ok=True)
    for n, r in enumerate(rows, 1):
        img = root / "images" / r["split"] / r["file"]
        box = [float(r[c]) for c in ("x1", "y1", "x2", "y2")]
        k, im = predict_one(runner, bodyparts, img, box)
        h, w = im.shape[:2]
        box = [max(box[0], 0), max(box[1], 0), min(box[2], w), min(box[3], h)]
        lbl = root / "labels" / r["split"] / (img.stem + ".txt")
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text(yolo_line(box, k, w, h, a.pcutoff) + "\n")
        pv = draw(im, k, a.pcutoff)
        s = 960 / max(h, w)
        cv2.imwrite(str(root / "preview" / img.name), cv2.resize(pv, (int(w * s), int(h * s))))
        if n % 25 == 0:
            print(n, "/", len(rows), flush=True)
    splits = sorted({r["split"] for r in rows})
    (root / "data.yaml").write_text(yaml.safe_dump(dict(
        path=str(root.resolve()), train="images/train", val="images/val" if "val" in splits else "images/train",
        kpt_shape=[18, 3], flip_idx=FLIP, names={0: "cow"}, kpt_names={0: NAMES}), sort_keys=False))
    print(len(rows), "frames labelled")


def evaluate(a):
    root = Path(a.dir)
    runner, bodyparts = load_runner(a.device)
    err = {n: [] for n in NAMES}
    conf_vis, conf_out = [], []
    for img in sorted(root.glob("images/**/*.jpg")):  # images/<split>/ or flat images/
        w, h = ImageOps.exif_transpose(Image.open(img)).size
        for line in open(root / "labels" / img.parent.relative_to(root / "images") / (img.stem + ".txt")):
            g = np.array(line.split(), float)
            if not len(g):
                continue
            cx, cy, bw, bh = g[1:5] * [w, h, w, h]
            box = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
            gk = g[5:].reshape(-1, 3) * [w, h, 1]
            k, _ = predict_one(runner, bodyparts, img, box)
            s = np.sqrt(bw * bh)
            for j, n in enumerate(NAMES):
                if gk[j, 2] > 0:
                    err[n].append(np.linalg.norm(k[j, :2] - gk[j, :2]) / s)
                    conf_vis.append(k[j, 2])
                else:
                    conf_out.append(k[j, 2])
    print("error / sqrt(box area): median, share < 0.1")
    for n in NAMES:
        e = np.array(err[n])
        print(f"  {n:17s} {np.median(e):.3f} {np.mean(e < .1):4.0%}  n={len(e)}")
    allv = np.concatenate([np.array(v) for v in err.values()])
    print(f"all: median {np.median(allv):.3f}, <0.1: {np.mean(allv < .1):.0%}")
    for t in (0.2, 0.3, 0.4, 0.5):
        print(f"pcutoff {t}: labelled points kept {np.mean(np.array(conf_vis) >= t):.0%},"
              f" unlabelled points shown {np.mean(np.array(conf_out) >= t):.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("predict")
    p.add_argument("dir")
    p.add_argument("--pcutoff", type=float, default=0.3)
    p.add_argument("--device", default="cpu")
    p.set_defaults(f=predict)
    p = sp.add_parser("eval")
    p.add_argument("dir")
    p.add_argument("--device", default="cpu")
    p.set_defaults(f=evaluate)
    a = ap.parse_args()
    a.f(a)
