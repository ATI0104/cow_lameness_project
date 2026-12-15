"""Picks frames from cow_lameness_dataset for keypoint annotation (pose bootstrap).

N frames, at most one per clip and MAX_PER_COW per cow, spread as evenly as possible over the cells
source x camera x view x label (round robin over cells, random clip within a cell). Frames flagged
multi_cow are skipped (other cows would need skeletons too), and so are the first and last 10% of a
clip (cow entering/leaving). Side views get a random frame, front/back views the frame with the
largest box (cow closest to the camera). Full-resolution frames are saved with the clip's box.

    python pose_seed_frames.py [--n 400] [--seed 0] [--out ../pose_data/seed_frames]

Writes OUT/images/<split>/<clip>_fNNNNN.jpg and OUT/frames.csv (file, split, clip, cow_id, source,
camera, view, label, frame, x1, y1, x2, y2; box = the dataset box, 5% grown).
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "cow_lameness_dataset"


def main(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    rng = random.Random(a.seed)
    meta = list(csv.DictReader(open(DS / "metadata.csv")))
    cells = defaultdict(list)
    for r in meta:
        cells[r["source"], r["camera"], r["view"], r["label"]].append(r)
    for v in cells.values():
        rng.shuffle(v)
    per_cow, picked, rows = defaultdict(int), set(), []
    keys = sorted(cells)
    while len(rows) < a.n and any(cells.values()):
        for k in keys:
            if len(rows) >= a.n:
                break
            while cells[k]:
                r = cells[k].pop()
                if per_cow[r["cow_id"]] >= a.max_per_cow or r["clip"] in picked:
                    continue
                d = DS / r["split"] / r["label"]
                boxes = list(csv.DictReader(open(d / f"{r['clip']}.csv")))
                n = len(boxes)
                ok = [i for i in range(int(0.1 * n), int(0.9 * n) + 1)
                      if i < n and boxes[i]["multi_cow"] == "0" and boxes[i]["interpolated"] in ("0", "False")]
                if not ok:
                    continue
                i = rng.choice(ok)
                if r["view"] == "front_back":
                    # front/back cameras look down the corridor: a random frame often has the cow far
                    # away, small and blurred; take the frame where it is closest (largest box)
                    i = max(ok, key=lambda j: (float(boxes[j]["x2"]) - float(boxes[j]["x1"]))
                            * (float(boxes[j]["y2"]) - float(boxes[j]["y1"])))
                cap = cv2.VideoCapture(str(d / f"{r['clip']}.mp4"))
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                got, im = cap.read()
                cap.release()
                if not got:
                    continue
                name = f"{r['clip']}_f{i:05d}.jpg"
                (out / "images" / r["split"]).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / "images" / r["split"] / name), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                b = boxes[i]
                rows.append(dict(file=name, split=r["split"], clip=r["clip"], cow_id=r["cow_id"], source=r["source"],
                                 camera=r["camera"], view=r["view"], label=r["label"], frame=i,
                                 x1=b["x1"], y1=b["y1"], x2=b["x2"], y2=b["y2"]))
                picked.add(r["clip"])
                per_cow[r["cow_id"]] += 1
                break
    with open(out / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    c = defaultdict(int)
    for r in rows:
        c[r["split"]] += 1
    print(len(rows), "frames,", len(per_cow), "cows,", dict(c))
    t = defaultdict(int)
    for r in rows:
        t[r["source"], r["camera"], r["view"], r["label"]] += 1
    for k in sorted(t):
        print(" ", k, t[k])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--max-per-cow", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "pose_data" / "seed_frames"))
    main(ap.parse_args())
