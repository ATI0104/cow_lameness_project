"""Find where each labelled image sits inside its source clip frame.

Template-matches every labelled image against nearby frames of its clip, under two readings of the
number in the file name (clip frame, or source-video frame) and offsets -2..+2. Read-only.
Writes <out>/crops.csv (best match and crop rectangle per image) and prints a summary.
"""
import argparse
import collections
import pathlib
import re

import cv2
import numpy as np
import pandas as pd

OFFSETS = range(-2, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"X:\cow_lameness_dataset")
    ap.add_argument("--pose-roots", nargs="+",
                    default=[r"C:\tleap\raw\pose_v1", r"C:\tleap\raw_test\seed_400_test_not_for_train"])
    ap.add_argument("--out", default=r"C:\tleap\clipcheck")
    ap.add_argument("--limit", type=int, default=0, help="check only this many clips (quick test)")
    a = ap.parse_args()

    root = pathlib.Path(a.dataset)
    cm = pd.read_csv(root / "metadata.csv").set_index("clip")
    items, no_clip = [], 0
    for pr in map(pathlib.Path, a.pose_roots):
        meta = pd.read_csv(pr / "metadata.csv")
        imgs = {p.name: p for p in (pr / "images").rglob("*") if p.is_file()}
        for r in meta.to_dict("records"):
            m = re.search(r"_f(\d+)\.\w+$", str(r["file"]))
            clip = r.get("clip")
            if isinstance(clip, str) and m and clip in cm.index:
                items.append({"file": r["file"], "split": r["split"], "clip": clip,
                              "f": int(m.group(1)), "img": imgs[r["file"]],
                              "start": int(cm.loc[clip, "start_frame"])})
            else:
                no_clip += 1
    print(f"images with a clip: {len(items)} | without (phone photos or unknown clip): {no_clip}")

    by_clip = collections.defaultdict(list)
    for it in items:
        by_clip[it["clip"]].append(it)
    clips = list(by_clip)[: a.limit] if a.limit else list(by_clip)

    rows = []
    for n, clip in enumerate(clips, 1):
        its, info = by_clip[clip], cm.loc[clip]
        path = root / info["split"] / info["label"] / f"{clip}.mp4"
        cands = lambda it: [(h, b + d, d) for h, b in (("clip", it["f"]), ("src", it["f"] - it["start"]))
                            for d in OFFSETS]
        needed = {k for it in its for _, k, _ in cands(it) if 0 <= k < info["frames"]}
        frames, cap, i = {}, cv2.VideoCapture(str(path)), 0
        while needed and i <= max(needed):
            ok, fr = cap.read()
            if not ok:
                break
            if i in needed:
                frames[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            i += 1
        cap.release()
        side = pd.read_csv(path.with_suffix(".csv")).set_index("frame")
        for it in its:
            tm = cv2.imread(str(it["img"]), cv2.IMREAD_GRAYSCALE)
            best = {"score": -1.0}
            for hyp, k, d in cands(it):
                fr = frames.get(k)
                if fr is None or tm.shape[0] > fr.shape[0] or tm.shape[1] > fr.shape[1]:
                    continue
                _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(fr, tm, cv2.TM_CCOEFF_NORMED))
                if mx > best["score"]:
                    best = {"score": float(mx), "hyp": hyp, "d": d, "clip_frame": k, "x": loc[0], "y": loc[1]}
            row = {"file": it["file"], "split": it["split"], "clip": clip, "f": it["f"],
                   "w": tm.shape[1], "h": tm.shape[0], **best}
            if best["score"] > 0 and best["clip_frame"] in side.index:
                b = side.loc[best["clip_frame"]]
                row.update({"box_minus_crop_left": b["x1"] - best["x"], "box_minus_crop_top": b["y1"] - best["y"],
                            "crop_minus_box_right": best["x"] + tm.shape[1] - b["x2"],
                            "crop_minus_box_bottom": best["y"] + tm.shape[0] - b["y2"]})
            rows.append(row)
        if n % 10 == 0 or n == len(clips):
            print(f"  {n}/{len(clips)} clips")

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "crops.csv", index=False)
    good = df[df["score"] >= 0.9]
    print(f"\nchecked {len(df)} images | score quantiles (min, 5%, median):",
          [round(float(v), 3) for v in df["score"].quantile([0, 0.05, 0.5])])
    print(f"matched with score >= 0.9: {len(good)} of {len(df)}")
    print("\nwinning reading (hypothesis, offset d) among matches:")
    print(good.groupby(["hyp", "d"]).size().to_string())
    marg = [c for c in df.columns if "box" in c]
    if len(good) and marg:
        print("\nmedian crop vs box (pixels, box grown 5%):")
        print(good[marg].median().round(1).to_string())
    print("\nworst 5 matches:")
    print(df.sort_values("score").head(5)[["file", "clip", "f", "w", "h", "score"]].to_string(index=False))
    print("\nwrote", out / "crops.csv")


if __name__ == "__main__":
    main()
