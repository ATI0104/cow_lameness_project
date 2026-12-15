"""Extract the frames BEFORE each labelled frame from its clip, for the temporal (sequence) model.

Reads the crops.csv file in C:/tleap/clipcheck (made by check_crops.py: which clip frame each labelled image is,
and where it sits inside that frame). For each labelled image it saves the frames
clip_frame - stride*j (j = 1 .. seq-1, clamped at frame 0) into a LOCAL cache folder, cut with the same
rectangle as the labelled image so keypoint coordinates stay valid.

Everything stays on this computer. The cache is a processed version of the SLU data: delete it
with the rest of the data after the exam (see the data use agreement).
Read-only on the dataset. Safe to re-run: existing files are skipped.
"""
import argparse
import collections
import pathlib

import cv2
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"X:\cow_lameness_dataset")
    ap.add_argument("--crops", default=r"C:\tleap\clipcheck\crops.csv")
    ap.add_argument("--cache", default=r"C:\tleap\seqcache")
    ap.add_argument("--seq", type=int, default=3)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--min-score", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=0, help="only this many clips (quick test)")
    a = ap.parse_args()

    root, cache = pathlib.Path(a.dataset), pathlib.Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    cm = pd.read_csv(root / "metadata.csv").set_index("clip")
    df = pd.read_csv(a.crops)
    good = df[df["score"] >= a.min_score]
    print(f"{len(good)} of {len(df)} labelled images matched a clip frame (score >= {a.min_score})")

    by_clip = collections.defaultdict(list)
    for r in good.to_dict("records"):
        by_clip[r["clip"]].append(r)
    clips = list(by_clip)[: a.limit] if a.limit else list(by_clip)

    written = skipped = clamped = 0
    for n, clip in enumerate(clips, 1):
        info = cm.loc[clip]
        path = root / info["split"] / info["label"] / f"{clip}.mp4"
        jobs, needed = [], set()
        for r in by_clip[clip]:
            stem = pathlib.Path(r["file"]).stem
            for j in range(1, a.seq):
                idx = int(r["clip_frame"]) - j * a.stride
                if idx < 0:
                    idx = 0
                    clamped += 1
                out = cache / f"{stem}_s{a.stride}_p{j}.jpg"
                if out.exists():
                    skipped += 1
                    continue
                jobs.append((idx, out, r))
                needed.add(idx)
        if not needed:
            continue
        cap, i, frames = cv2.VideoCapture(str(path)), 0, {}
        while i <= max(needed):
            ok, fr = cap.read()
            if not ok:
                break
            if i in needed:
                frames[i] = fr
            i += 1
        cap.release()
        for idx, out, r in jobs:
            fr = frames.get(idx)
            if fr is None:
                print("  could not read frame", idx, "of", clip)
                continue
            x, y, w, h = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
            cv2.imwrite(str(out), fr[y:y + h, x:x + w], [cv2.IMWRITE_JPEG_QUALITY, 95])
            written += 1
        if n % 10 == 0 or n == len(clips):
            print(f"  {n}/{len(clips)} clips")
    print(f"written {written} | already present {skipped} | clamped at clip start {clamped}")
    print("cache:", cache)


if __name__ == "__main__":
    main()
