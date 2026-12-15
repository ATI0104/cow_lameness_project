"""Builds the YOLO-pose dataset from the pulled pose_seed annotations (+ the colleague's 39 photos).

- Frames come from `pose_cvat.py pull` (PULL_DIR, all in labels/train). Frames whose skeleton the
  annotators deleted (empty label file) are left out: the cow is still in the picture, so they would
  be wrong negatives.
- Split by cow, as in ../cow_lameness_dataset (pose_data/seed_frames/frames.csv): 30 frames of the
  test cows (QUOTA: 15/15 side vs front/back, static vs handheld, induced vs clinical) form `test`,
  also hardlinked into --test-out (seed_400_test_not_for_train); the other test-cow frames go to `val`
  with the val cows, so `train` shares no cow with `test`.
- The 39 photos (keypoints from seed_v2, boxes from the hand-corrected detector_data/photos_39: per cow
  the box holding most of its visible keypoints) go to `train`.
Images are hardlinked. Writes data.yaml (train/val/test) and metadata.csv.

    python pose_dataset.py [--pull ../pose_data/seed_400_pull] [--out ../pose_data/pose_v1] [--test-out ../pose_data/seed_400_test_not_for_train]
"""
import argparse
import collections
import csv
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["nose", "eye", "head", "neck", "back_front", "back_mid", "back_rear", "tail", "elbow",
         "front_left_knee", "front_left_hoof", "front_right_knee", "front_right_hoof",
         "rear_right_knee", "rear_right_hoof", "rear_thigh", "rear_left_knee", "rear_left_hoof"]
FLIP = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 9, 10, 16, 17, 15, 13, 14]


# Test frames per (view, camera, source): 15/15 side vs front_back, static vs handheld, induced vs
# clinical. The test cows have only 4 induced front/back frames, so induced is mostly side view.
QUOTA = {("side", "static", "induced"): 5, ("side", "handheld", "induced"): 6,
         ("front_back", "handheld", "induced"): 3, ("front_back", "static", "induced"): 1,
         ("side", "static", "clinical"): 2, ("side", "handheld", "clinical"): 2,
         ("front_back", "static", "clinical"): 7, ("front_back", "handheld", "clinical"): 4}


def pick_test(rows, seed):
    """QUOTA frames per cell, spreading each cell over as many cows as possible."""
    rng = random.Random(seed)
    used = collections.Counter()
    out = []
    for cell, k in QUOTA.items():
        g = [r for r in rows if (r["view"], r["camera"], r["source"]) == cell]
        if len(g) < k:
            raise SystemExit(f"only {len(g)} frames for {cell}, need {k}")
        rng.shuffle(g)
        for _ in range(k):
            r = min(g, key=lambda r: used[r["cow_id"]])  # least-used cow first
            g.remove(r)
            used[r["cow_id"]] += 1
            out.append(r)
    return out


def photo_labels(kp_file, box_file):
    boxes = []
    if box_file.exists():
        for line in box_file.read_text().split("\n"):
            v = line.split()
            if v:
                cx, cy, w, h = map(float, v[1:5])
                boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    lines, fixed = [], 0
    for line in kp_file.read_text().split("\n"):
        v = line.split()
        if not v:
            continue
        k = v[5:]
        pts = [(float(k[3 * i]), float(k[3 * i + 1])) for i in range(18) if int(float(k[3 * i + 2])) > 0]
        inside = lambda b: sum(b[0] <= x <= b[2] and b[1] <= y <= b[3] for x, y in pts)
        b = max(boxes, key=inside) if boxes else None
        if b is not None and inside(b) > 0:
            v[1:5] = [f"{x:.6f}" for x in ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1])]
            fixed += 1
        lines.append(" ".join(v))
    return lines, fixed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pull", default=ROOT / "pose_data/seed_400_pull", type=Path)
    ap.add_argument("--frames", default=ROOT / "pose_data/seed_frames/frames.csv", type=Path)
    ap.add_argument("--photos", default=ROOT / "pose_data/seed_v2", type=Path)
    ap.add_argument("--photo-boxes", default=ROOT / "detector_data/photos_39", type=Path)
    ap.add_argument("--out", default=ROOT / "pose_data/pose_v1", type=Path)
    ap.add_argument("--test-out", default=ROOT / "pose_data/seed_400_test_not_for_train", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for d in (a.out, a.test_out):
        if d.exists():
            raise SystemExit(f"{d} exists")

    lab = {p.stem: p for p in (a.pull / "labels/train").glob("*.txt") if p.read_text().strip()}
    rows = [r for r in csv.DictReader(open(a.frames)) if r["file"][:-4] in lab]
    dropped = sum(1 for _ in (a.pull / "labels/train").glob("*.txt")) - len(lab)
    test = pick_test([r for r in rows if r["split"] == "test"], a.seed)
    test_files = {r["file"] for r in test}
    meta = []
    for r in rows:
        split = "test" if r["file"] in test_files else ("val" if r["split"] in ("val", "test") else "train")
        meta.append(dict(file=r["file"], split=split, origin="seed_frames", cow_id=r["cow_id"], source=r["source"],
                         camera=r["camera"], view=r["view"], label=r["label"], clip=r["clip"]))

    # test frames go only to test_out, never into the training dataset
    for s in ("train", "val"):
        (a.out / "images" / s).mkdir(parents=True)
        (a.out / "labels" / s).mkdir(parents=True)
    for d in ("images", "labels"):
        (a.test_out / d).mkdir(parents=True)
    for m in meta:
        stem = m["file"][:-4]
        img_dir, lab_dir = ((a.test_out / "images", a.test_out / "labels") if m["split"] == "test" else
                            (a.out / "images" / m["split"], a.out / "labels" / m["split"]))
        os.link(a.pull / "images/train" / m["file"], img_dir / m["file"])
        os.link(lab[stem], lab_dir / (stem + ".txt"))

    fixed = n_photo_cows = 0
    for img in sorted((a.photos / "images").glob("*/*.jpg")):
        lines, f = photo_labels(a.photos / "labels" / img.parent.name / (img.stem + ".txt"),
                                a.photo_boxes / "labels/train" / (img.stem + ".txt"))
        fixed += f
        n_photo_cows += len(lines)
        os.link(img, a.out / "images/train" / img.name)
        (a.out / "labels/train" / (img.stem + ".txt")).write_text("\n".join(lines) + "\n")
        meta.append(dict(file=img.name, split="train", origin="photos_39", cow_id="", source="photo", camera="phone",
                         view="", label="", clip=""))

    for d, rows_ in ((a.out, [m for m in meta if m["split"] != "test"]),
                     (a.test_out, [m for m in meta if m["split"] == "test"])):
        with open(d / "metadata.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(meta[0]))
            w.writeheader()
            w.writerows(rows_)
    y = [f"path: {a.out.resolve()}", "train: images/train", "val: images/val",
         "kpt_shape: [18, 3]", f"flip_idx: {FLIP}", "names:", "  0: cow", "kpt_names:", "  0:"] + \
        [f"    - {n}" for n in NAMES]
    (a.out / "data.yaml").write_text("\n".join(y) + "\n")

    print(f"left out {dropped} frames without a skeleton; photos: {n_photo_cows} cows, {fixed} boxes from photos_39")
    c = collections.Counter((m["split"], m["origin"], m["view"]) for m in meta)
    for k in sorted(c):
        print(" ", *k, c[k])
    cows = collections.defaultdict(set)
    for m in meta:
        if m["cow_id"]:
            cows[m["split"]].add(m["cow_id"])
    print("cows:", {s: len(v) for s, v in cows.items()}, "train/test overlap:", len(cows["train"] & cows["test"]))


if __name__ == "__main__":
    main()
