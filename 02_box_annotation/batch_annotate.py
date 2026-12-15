"""
Batch GT generation: runs sam3_semantic_track on every video under INPUT_DIR and mirrors
the folder structure under OUTPUT_DIR, with one CSV per video instead of the video:

    OUTPUT_DIR/<same subfolders>/<video_stem>.csv
        frame, x1, y1, x2, y2, confidence

Only the main (filmed) cow is written, one row per frame it is visible in; frames without
a cow have no row. confidence is SAM 3's per-frame score (see sam3_semantic_track.py).

The full detail goes to a second mirrored tree (default OUTPUT_DIR + "_raw"), so filters can
be tuned later without re-running SAM 3:
    <video_stem>_tracks_raw.csv   every SAM 3 track
    <video_stem>_tracks.csv       main cow with pass_id / at_edge, empty rows for gaps

Videos whose CSV already exists are skipped, so an interrupted run resumes where it stopped.
Failed videos are logged to OUTPUT_DIR/failures.log and the batch continues.
OUTPUT_DIR/batch_log.csv gets one line per processed video (frames, passes, time, ...).

Example (from /home/ati/Desktop/cow):
    .venv/bin/python "Cow Detection/batch_annotate.py" clinical_25fps annotations/clinical_25fps

--shard K/N splits the work over N machines/GPUs: this process takes every N-th video
(sorted by relative path, starting at index K). The split is over all videos, not only the
unfinished ones, so it is stable across reruns and machines. With N > 1 the logs are named
batch_log_shardKofN.csv / failures_shardKofN.log, so shards never append to the same file.
"""

import argparse
import csv
import time
import traceback
from pathlib import Path

import torch

from sam3_semantic_track import RAW_COLUMNS, make_predictor, run_sam3, write_csv, write_gt

VIDEO_EXTS = {".mp4", ".wmv", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg"}
OUT_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "confidence"]
LOG_COLUMNS = ["video", "status", "frames", "cow_frames", "passes", "main_tracks", "all_tracks", "seconds"]


def find_videos(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def append_log(path: Path, row: dict):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--raw-dir", type=Path, help="detail CSV tree (default: OUTPUT_DIR + '_raw')")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1008)
    ap.add_argument("--overwrite", action="store_true", help="re-process videos that already have a CSV")
    ap.add_argument("--limit", type=int, help="process at most N videos (for testing)")
    ap.add_argument("--shard", default="0/1", help="K/N: process only shard K (0-based) of N")
    args = ap.parse_args()
    k, n = map(int, args.shard.split("/"))
    if not 0 <= k < n:
        ap.error(f"--shard {args.shard}: need 0 <= K < N")
    suffix = f"_shard{k}of{n}" if n > 1 else ""
    log_csv = args.output_dir / f"batch_log{suffix}.csv"
    fail_log = args.output_dir / f"failures{suffix}.log"

    out_dir = args.output_dir
    raw_dir = args.raw_dir or out_dir.with_name(out_dir.name + "_raw")
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(find_videos(args.input_dir), key=lambda v: v.relative_to(args.input_dir).as_posix())
    videos = videos[k::n]
    todo = [v for v in videos
            if args.overwrite or not (out_dir / v.relative_to(args.input_dir)).with_suffix(".csv").exists()]
    print(f"{len(videos)} videos under {args.input_dir} (shard {k}/{n}), {len(videos) - len(todo)} already done, "
          f"{len(todo)} to process", flush=True)
    if args.limit:
        todo = todo[:args.limit]
    if not todo:
        return

    predictor = make_predictor(args.conf, args.imgsz)  # model loads once, reused for every video
    t_start, done, failed = time.time(), 0, 0
    for i, video in enumerate(todo, 1):
        rel = video.relative_to(args.input_dir)
        out_csv = (out_dir / rel).with_suffix(".csv")
        raw_base = raw_dir / rel.parent / rel.stem
        print(f"[{i}/{len(todo)}] {rel}", flush=True)
        t0 = time.time()
        try:
            rows = run_sam3(predictor, str(video))
            write_csv(Path(f"{raw_base}_tracks_raw.csv"), RAW_COLUMNS, rows)
            gt, info = write_gt(str(video), rows, Path(f"{raw_base}_tracks.csv"))
            write_csv(out_csv, OUT_COLUMNS, [{**r, "confidence": r["score"]} for r in gt])
            append_log(log_csv,
                       {"video": rel, "status": "ok", **info, "seconds": round(time.time() - t0)})
            done += 1
        except Exception as e:
            failed += 1
            with open(fail_log, "a") as f:
                f.write(f"=== {rel}  ({time.strftime('%Y-%m-%d %H:%M:%S')})\n{traceback.format_exc()}\n")
            append_log(log_csv,
                       {"video": rel, "status": f"failed: {type(e).__name__}", "seconds": round(time.time() - t0)})
            print(f"  FAILED: {type(e).__name__}: {e} (see {fail_log.name})", flush=True)
            if isinstance(e, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
                predictor = make_predictor(args.conf, args.imgsz)

        elapsed = time.time() - t_start
        eta = elapsed / i * (len(todo) - i)
        print(f"  {time.time() - t0:.0f}s for this video; elapsed {elapsed / 3600:.1f} h, "
              f"ETA {eta / 3600:.1f} h", flush=True)

    print(f"Batch finished: {done} ok, {failed} failed, {(time.time() - t_start) / 3600:.1f} h")


if __name__ == "__main__":
    main()
