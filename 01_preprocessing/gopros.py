#!/usr/bin/env python3
"""Build a lameness-score-sorted copy of the induced-lameness cow video dataset.
These videos were already cut up, so they were just renamed and copied over

Input layout:   <src>/<CowID>/<IND_folder>/<file>.wmv|mp4
Output layout:  <dst>/0 .. <dst>/4/cow_<CowID>_<seq>.<ext>
                <dst>/manifest.csv   (source_file, new_file)

Score = the integer just before the "(clip)" suffix in the file name, e.g.
  Cow718_1_20190918_IND2_LH_2(3).wmv  -> 2
Cow ID is taken from the top-level folder name (some file names lack it).
Sequence numbers run per cow, starting at 0, across all score folders.

Usage:
  python gopros.py SRC DST            # copy
  python gopros.py SRC DST --dry-run  # only print/write manifest
"""
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

VIDEO_EXT = {".wmv", ".mp4"}
CLIP_SUFFIX = re.compile(r"\s*_?\(.*\)\s*$")   # "(1)", "_(1)", " (2)", "(again)", "(_4)"
TRAILING_SCORE = re.compile(r"(\d)$")


def parse_score(stem: str):
    """Return (score, note). note is '' when the score was read normally."""
    core = CLIP_SUFFIX.sub("", stem)
    m = TRAILING_SCORE.search(core)
    if m and 0 <= int(m.group(1)) <= 4:
        return int(m.group(1)), ""
    # Fallback: baseline file whose score token is missing (e.g. ..._BAS1_NO(1))
    if re.search(r"_BAS\d*(del\d+)?_NO$", core):
        return 0, "score missing, inferred 0 from baseline"
    return None, "could not parse score"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.src.is_dir():
        sys.exit(f"Source directory not found: {args.src}")

    files = sorted(
        p for p in args.src.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXT
    )
    if not files:
        sys.exit("No .wmv/.mp4 files found.")

    rows, skipped, notes = [], [], []
    counters = {}  # cow id -> next sequence number

    for f in files:
        rel = f.relative_to(args.src)
        cow = rel.parts[0]
        score, note = parse_score(f.stem)
        if score is None:
            skipped.append((str(f), note))
            continue
        if note:
            notes.append((str(f), note))
        seq = counters.get(cow, 0)
        counters[cow] = seq + 1
        new = args.dst / str(score) / f"cow_{cow}_{seq}{f.suffix.lower()}"
        rows.append((f, new))

    if not args.dry_run:
        for s in range(5):
            (args.dst / str(s)).mkdir(parents=True, exist_ok=True)
        for src, new in rows:
            shutil.copy2(src, new)
    else:
        args.dst.mkdir(parents=True, exist_ok=True)

    with open(args.dst / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source_file", "new_file"])
        for src, new in rows:
            w.writerow([str(src), str(new)])

    per_score = {s: sum(1 for _, n in rows if n.parent.name == str(s)) for s in range(5)}
    print(f"{'Would copy' if args.dry_run else 'Copied'} {len(rows)} files: {per_score}")
    for p, n in notes:
        print(f"NOTE    {p}: {n}")
    for p, n in skipped:
        print(f"SKIPPED {p}: {n}")


if __name__ == "__main__":
    main()
