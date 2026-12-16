"""
SAM 3 text-prompted ("cow") video tracking. SAM 3 runs its own
detector on every frame, so cows that appear after frame 0 (or after a cut) get new
track IDs instead of being missed.

SAM 3 also produces many short-lived tracks for background cows and fragments of the
main cow (head, rump). These are kept in the raw CSV and removed from the GT CSV.

Outputs next to the video:
  - <video_stem>_tracks_raw.csv: every track, one row per frame per track
        frame, track_id, det_score, score, x1, y1, x2, y2, mask_area
  - <video_stem>_tracks.csv: only the main cow track(s), plus one row with an empty
    track_id/box for each frame without one, so gaps are explicit
        ... same columns ..., pass_id, at_edge
score is SAM 3's per-frame confidence that the tracked object is present (sigmoid of its
object score; on a track's first frame it is the detection score). det_score is the score of
the detection that started the track and is constant per track.

pass_id numbers the walks past the camera. SAM 3 can give the same track_id to the cow on
two passes (it re-identifies her), so a new pass starts on a track_id change or after
PASS_GAP_FRAMES frames without a cow. at_edge=1 means the box touches the edge of the
picture (black pillarbox/letterbox bars excluded), i.e. the cow is probably cut off.

Re-run only the filtering (seconds, no SAM) with --from-raw.
"""

import argparse
import csv
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# sam3.pt lives in the parent of this scripts folder; must be downloaded manually from Hugging Face
SAM3_WEIGHTS = str(Path(__file__).resolve().parent.parent / "sam3.pt")
TEXT_PROMPT = "cow"
RAW_COLUMNS = ["frame", "track_id", "det_score", "score", "x1", "y1", "x2", "y2", "mask_area"]
GT_COLUMNS = RAW_COLUMNS + ["pass_id", "at_edge"]
MIN_TRACK_FRAMES = 25     # shorter tracks are flicker
MIN_AREA_RATIO = 0.25     # vs. the largest track's median mask area
PASS_GAP_FRAMES = 10      # frames without a cow that end a pass
EDGE_MARGIN = 5           # px from the picture edge that counts as touching it


def make_predictor(conf: float = 0.5, imgsz: int = 1008, save_video: bool = False):
    """Build a SAM 3 video predictor. It can be reused for many videos (the model loads once)."""
    from ultralytics.models.sam import SAM3VideoSemanticPredictor

    class Predictor(SAM3VideoSemanticPredictor):
        """Keeps the per-frame tracker scores, which the stock Results don't carry."""

        def postprocess(self, preds, img, orig_imgs):
            self.frame_scores = preds["obj_id_to_tracker_score"]
            return super().postprocess(preds, img, orig_imgs)

    overrides = dict(
        conf=conf,
        imgsz=imgsz,  # SAM 3 native size is 1008; must be a multiple of 14
        task="segment",
        mode="predict",
        model=SAM3_WEIGHTS,
        half=True,  # FP16; set False if you run on CPU
        save=save_video,
        verbose=False,
    )
    return Predictor(overrides=overrides)


def run_sam3(predictor, video: str) -> list[dict]:
    """Track all cows in one video; returns one dict per frame per track (RAW_COLUMNS)."""
    t0 = time.time()
    rows = []
    for frame_idx, r in enumerate(predictor(source=video, text=[TEXT_PROMPT], stream=True)):
        if r.boxes is not None and len(r.boxes):
            # boxes.data columns: x1, y1, x2, y2, track_id, det_score, cls (box = tight box around the mask)
            data = r.boxes.data.cpu().numpy()
            areas = r.masks.data.sum(dim=(1, 2)).cpu().numpy()
            for (x1, y1, x2, y2, tid, det_score, _), area in zip(data, areas):
                rows.append(dict(
                    frame=frame_idx, track_id=int(tid), det_score=round(float(det_score), 3),
                    score=round(float(predictor.frame_scores.get(int(tid), det_score)), 3),
                    x1=round(float(x1), 1), y1=round(float(y1), 1), x2=round(float(x2), 1), y2=round(float(y2), 1),
                    mask_area=int(area),
                ))
        if frame_idx % 250 == 0:
            print(f"  frame {frame_idx}  {(frame_idx + 1) / (time.time() - t0):.1f} fps", flush=True)
    print(f"  SAM 3 finished in {time.time() - t0:.0f}s")
    return rows


def write_csv(path: Path, columns: list, rows: list[dict], **fmt):
    """Write atomically (tmp file + rename), so an interrupted run never leaves a partial CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore", **fmt)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def read_raw(raw_csv: Path) -> list[dict]:
    with open(raw_csv) as f:
        return [dict(frame=int(r["frame"]), track_id=int(r["track_id"]), det_score=float(r["det_score"]),
                     score=float(r["score"]), **{k: float(r[k]) for k in ("x1", "y1", "x2", "y2")},
                     mask_area=int(r["mask_area"]))
                for r in csv.DictReader(f)]


def picture_bounds(video: str, samples: int = 10, thresh: int = 20):
    """(x1, y1, x2, y2) of the non-black picture area, ignoring pillarbox/letterbox bars,
    and the frame count."""
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    brightest = None
    for i in np.linspace(0, max(n - 1, 0), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightest = gray if brightest is None else np.maximum(brightest, gray)
    cap.release()
    if brightest is None:
        raise RuntimeError(f"Could not read {video}")
    cols = np.nonzero(brightest.max(axis=0) > thresh)[0]
    rows = np.nonzero(brightest.max(axis=1) > thresh)[0]
    return (cols[0], rows[0], cols[-1], rows[-1]), n


def main_track_ids(rows) -> set:
    """IDs of tracks that are long-lived and about as large as the biggest track."""
    areas = defaultdict(list)
    for r in rows:
        areas[r["track_id"]].append(r["mask_area"])
    medians = {tid: np.median(a) for tid, a in areas.items() if len(a) >= MIN_TRACK_FRAMES}
    if not medians:
        return set()
    biggest = max(medians.values())
    return {tid for tid, m in medians.items() if m >= MIN_AREA_RATIO * biggest}


def gt_rows(video: str, rows: list[dict]):
    """Filter raw rows down to the main cow and add pass_id/at_edge.
    Returns (gt rows, frame count, info dict)."""
    (px1, py1, px2, py2), n_frames = picture_bounds(video)
    n_frames = max(n_frames, max((r["frame"] for r in rows), default=-1) + 1)
    keep = main_track_ids(rows)
    by_frame = defaultdict(list)
    for r in rows:
        if r["track_id"] in keep:
            by_frame[r["frame"]].append(r)

    out = []
    pass_id, last_tid, last_frame = -1, None, None
    for frame_idx in sorted(by_frame):
        frame_rows = by_frame[frame_idx]
        # With several main cows in one frame, pass_id follows the largest one
        tid = max(frame_rows, key=lambda r: r["mask_area"])["track_id"]
        if tid != last_tid or frame_idx - last_frame > PASS_GAP_FRAMES:
            pass_id += 1
        last_tid, last_frame = tid, frame_idx
        for r in frame_rows:
            at_edge = int(r["x1"] <= px1 + EDGE_MARGIN or r["y1"] <= py1 + EDGE_MARGIN
                          or r["x2"] >= px2 - EDGE_MARGIN or r["y2"] >= py2 - EDGE_MARGIN)
            out.append({**r, "pass_id": pass_id, "at_edge": at_edge})

    info = dict(frames=n_frames, cow_frames=len(by_frame), passes=pass_id + 1,
                main_tracks=" ".join(map(str, sorted(keep))), all_tracks=len({r["track_id"] for r in rows}))
    return out, n_frames, info


def write_gt(video: str, rows: list[dict], out_csv: Path):
    """Write the detailed GT CSV, with an empty row for each frame without a cow.
    Returns (gt rows without the empty ones, info dict)."""
    gt, n_frames, info = gt_rows(video, rows)
    by_frame = defaultdict(list)
    for r in gt:
        by_frame[r["frame"]].append(r)
    full = [r for f in range(n_frames) for r in (by_frame.get(f) or [{"frame": f, "mask_area": 0}])]
    write_csv(out_csv, GT_COLUMNS, full)
    print(f"  Main track(s) [{info['main_tracks']}] of {info['all_tracks']}, {info['passes']} pass(es); "
          f"{n_frames - info['cow_frames']}/{n_frames} frames without a cow. GT boxes saved to {out_csv}")
    return gt, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1008)
    ap.add_argument("--save-video", action="store_true", help="write the annotated video to runs/segment/")
    ap.add_argument("--from-raw", action="store_true", help="skip SAM 3; rebuild the GT CSV from <stem>_tracks_raw.csv")
    args = ap.parse_args()

    stem = Path(args.video).with_name(Path(args.video).stem)
    raw_csv, gt_csv = Path(f"{stem}_tracks_raw.csv"), Path(f"{stem}_tracks.csv")
    if args.from_raw:
        rows = read_raw(raw_csv)
    else:
        rows = run_sam3(make_predictor(args.conf, args.imgsz, args.save_video), args.video)
        write_csv(raw_csv, RAW_COLUMNS, rows)
    write_gt(args.video, rows, gt_csv)
