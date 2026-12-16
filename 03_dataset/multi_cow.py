"""
Marks frames where more than one cow is visible, from boxes only (no decoding, no GPU).

two_boxes: the final annotation has two boxes that overlap less than MAX_OVERLAP (overlapping ones
  are usually fragments of one cow).
sam3_other_cow: a track in <stem>_tracks_raw.csv (SAM 3 finds every cow) stays clear of the final
  box, lasts at least MIN_FRAMES and has a median mask of at least MIN_MASK_AREA px. Smaller tracks
  were mostly fence, equipment or people on contact sheets. SAM 3 sometimes takes a person for a
  cow, and that isn't filtered here.

Writes final_dataset/multi_cow_frames.csv (video, frame, source) and multi_cow_summary.csv.
"""

import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import gt_review

MAX_OVERLAP, MIN_FRAMES, MIN_MASK_AREA = 0.2, 25, 8000


def ioa(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return 0.0 if w <= 0 or h <= 0 else w * h / ((a[2] - a[0]) * (a[3] - a[1]) + 1e-9)


def separate(boxes) -> bool:
    return len(boxes) > 1 and all(max(ioa(p, q), ioa(q, p)) < MAX_OVERLAP
                                  for i, p in enumerate(boxes) for q in boxes[i + 1:])


def flags_of(item):
    t, (_, boxes) = item
    ds, rel = t.split("/", 1)
    tracks = defaultdict(list)
    with open(gt_review.ROOT / gt_review.RAW[ds] / f"{rel}_tracks_raw.csv") as f:
        for r in csv.DictReader(f):
            frame = int(r["frame"])
            if frame in boxes:
                b = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
                if max(max(ioa(b, m), ioa(m, b)) for m in boxes[frame]) < MAX_OVERLAP:
                    tracks[r["track_id"]].append((frame, float(r["mask_area"])))
    flags = {}
    for rows in tracks.values():
        if len(rows) >= MIN_FRAMES and np.median([x[1] for x in rows]) >= MIN_MASK_AREA:
            flags.update({x[0]: "sam3_other_cow" for x in rows})
    flags.update({f: "two_boxes" for f, b in boxes.items() if separate(b)})
    return t, flags


def instances(frames) -> int:
    frames = sorted(frames)
    return 1 + int((np.diff(frames) > 1).sum()) if frames else 0


def main():
    final = gt_review.final_boxes()
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(flags_of, sorted(final.items()), chunksize=10))
    with open(gt_review.OUT / "review_decisions.csv") as f:
        dec = {r["video"]: r for r in csv.DictReader(f)}
    total = defaultdict(lambda: [0, 0, 0])
    with open(gt_review.OUT / "multi_cow_frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "frame", "source"])
        for t, flags in res:
            for frame in sorted(flags):
                w.writerow([t, frame, flags[frame]])
            for src in ("two_boxes", "sam3_other_cow", "any"):
                fr = [k for k, v in flags.items() if src in (v, "any")]
                if fr:
                    for k in (("all", src), (dec[t]["dataset"], src)):
                        total[k][0] += len(fr)
                        total[k][1] += instances(fr)
                        total[k][2] += 1
    with open(gt_review.OUT / "multi_cow_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "source", "frames", "instances", "videos"])
        for k in sorted(total):
            w.writerow([*k, *total[k]])
            print(*k, total[k])


if __name__ == "__main__":
    main()
