#!/usr/bin/env python3
"""Find the lowest frame rate across the datasets and re-encode every video to it.

  python convert_fps.py                       # probe, then convert clinical/ and induced_final/
  python convert_fps.py --dry-run             # only probe and print the fps summary
  python convert_fps.py --fps 25              # force a target fps instead of the lowest found
  python convert_fps.py --jobs 4 --crf 16

Output goes to new folders next to the originals (e.g. clinical_25fps/), keeping the same
subfolder layout and file names (but always .mp4, video only, encoded like
create_segments.py: libx264, crf 16, yuv420p, even dimensions). The manifest CSVs are copied with their
new_file column rewritten to point at the converted files. Originals are never modified, and
outputs that already exist are skipped, so the script can be resumed.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASETS = ["clinical", "induced_final"]
VIDEO_EXTS = {".mp4", ".wmv", ".avi", ".mov", ".mkv", ".m4v"}


def probe_fps(path):
    """Nominal frame rate of the first video stream as a Fraction (None if unreadable)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate,avg_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    try:
        stream = json.loads(out.stdout)["streams"][0]
    except (json.JSONDecodeError, KeyError, IndexError):
        return None
    # r_frame_rate is the container's nominal rate; avg_frame_rate is wobbly on trimmed clips
    for key in ("r_frame_rate", "avg_frame_rate"):
        rate = stream.get(key, "0/0")
        num, _, den = rate.partition("/")
        if den and int(den) and int(num):
            return Fraction(int(num), int(den))
    return None


def fps_label(fps):
    return f"{float(fps):.3f}".rstrip("0").rstrip(".")


def convert(src, dst, fps, crf, preset):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    # same x264 encode as create_segments.py (ffmpeg engine), with an fps filter in front
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src),
        "-map", "0:v:0", "-an",
        "-vf", f"fps={fps.numerator}/{fps.denominator},pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-crf", str(crf), "-preset", preset, "-movflags", "+faststart",
        "-pix_fmt", "yuv420p", str(tmp),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        return False, result.stderr.strip()
    tmp.rename(dst)
    return True, ""


def rewrite_manifests(dataset, out_name):
    """Copy the dataset's CSVs, pointing new_file at the converted .mp4 files."""
    for csv_path in (ROOT / dataset).glob("*.csv"):
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
            fields = rows[0].keys() if rows else []
        if "new_file" in fields:
            for row in rows:
                p = Path(row["new_file"])
                if p.parts and p.parts[0] == dataset:
                    row["new_file"] = str(Path(out_name, *p.parts[1:]).with_suffix(".mp4"))
            with open(ROOT / out_name / csv_path.name, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        else:
            shutil.copy2(csv_path, ROOT / out_name / csv_path.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fps", type=str, help="target fps (e.g. 25 or 24000/1001); default: lowest found")
    ap.add_argument("--jobs", type=int, default=4, help="parallel ffmpeg processes")
    ap.add_argument("--crf", type=int, default=16, help="x264 quality (lower = better/larger), as in create_segments.py")
    ap.add_argument("--preset", default="medium", help="x264 preset")
    ap.add_argument("--dry-run", action="store_true", help="only probe and report")
    args = ap.parse_args()

    videos = sorted(
        p for d in DATASETS for p in (ROOT / d).rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    print(f"Probing {len(videos)} videos...")
    with ThreadPoolExecutor(max_workers=16) as pool:
        rates = dict(zip(videos, pool.map(probe_fps, videos)))

    counts = Counter((p.relative_to(ROOT).parts[0], r) for p, r in rates.items() if r)
    print("\nFrame rates found:")
    for (dataset, rate), n in sorted(counts.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        print(f"  {dataset:15s} {fps_label(rate):>8s} fps  ({rate})  x{n}")

    lowest = min(r for r in rates.values() if r)
    lowest_files = [p.relative_to(ROOT) for p, r in rates.items() if r == lowest]
    print(f"\nLowest fps: {fps_label(lowest)} ({lowest}), e.g. {lowest_files[0]}")

    target = Fraction(args.fps) if args.fps else lowest
    print(f"Target fps: {fps_label(target)} ({target})")
    if args.dry_run:
        return

    out_names = {d: f"{d}_{fps_label(target)}fps" for d in DATASETS}
    jobs = []
    for src, rate in rates.items():
        if rate is None:
            continue
        rel = src.relative_to(ROOT)
        dst = (ROOT / out_names[rel.parts[0]]).joinpath(*rel.parts[1:]).with_suffix(".mp4")
        if not dst.exists():
            jobs.append((src, dst))

    print(f"\nConverting {len(jobs)} videos ({len(rates) - len(bad) - len(jobs)} already done)...")
    failed = []
    pool = ThreadPoolExecutor(max_workers=args.jobs)
    try:
        futures = {pool.submit(convert, s, d, target, args.crf, args.preset): s for s, d in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            src = futures[fut]
            ok, err = fut.result()
            status = "ok" if ok else "FAILED"
            print(f"  [{i}/{len(jobs)}] {status}  {src.relative_to(ROOT)}", flush=True)
            if not ok:
                failed.append((src, err))
    except KeyboardInterrupt:
        # Ctrl+C also reaches the running ffmpeg processes, which exit non-zero and have their
        # .tmp.mp4 removed by convert(); queued jobs are dropped. Rerun to resume.
        print("\nInterrupted: stopping running jobs, rerun to resume.", flush=True)
        pool.shutdown(wait=True, cancel_futures=True)
        sys.exit(130)
    pool.shutdown()

    for d in DATASETS:
        (ROOT / out_names[d]).mkdir(exist_ok=True)
        rewrite_manifests(d, out_names[d])

    print(f"\nDone. Output: {', '.join(out_names.values())}")
    if failed:
        print(f"{len(failed)} failed:")
        for src, err in failed:
            print(f"  {src.relative_to(ROOT)}: {err.splitlines()[-1] if err else 'unknown error'}")
        sys.exit(1)


if __name__ == "__main__":
    main()
