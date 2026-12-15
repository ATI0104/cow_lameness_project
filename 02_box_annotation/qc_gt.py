"""
Quality check of the GT detail files (<stem>_tracks.csv from sam3_semantic_track.py /
batch_annotate.py). Looks for signs of missing or wrong boxes and writes one row per video
to RAW_DIR/qc.csv, most suspicious first, so review in CVAT can start at the top.

Per video:
  gap_frames      frames without a box inside a pass (gaps shorter than PASS_GAP_FRAMES)
  mid_breaks      passes that start or end while the box is not at the picture edge and not at
                  the start/end of the video: the cow appeared/vanished mid-picture, so SAM
                  probably lost her for a while
  id_switches     pass changes without a gap (SAM gave the same walk a new track_id)
  multi_frames    frames with more than one main box (a second cow, or a duplicate fragment)
  size_jumps      frame-to-frame box area changes above SIZE_JUMP inside a pass (leg or head
                  lost, or the box jumped to another cow)
  passes, cow_frames, frames
suspicion is a rough weighted sum of the above, only for sorting.

Example (from /home/ati/Desktop/cow):
    .venv/bin/python "Cow Detection/qc_gt.py" induced_bbox_raw
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from sam3_semantic_track import PASS_GAP_FRAMES

SIZE_JUMP = 1.5  # area ratio between consecutive frames
QC_COLUMNS = ["video", "suspicion", "frames", "cow_frames", "passes", "gap_frames", "mid_breaks",
              "id_switches", "multi_frames", "size_jumps"]


def read_tracks(path: Path):
    """Returns (frame count, {frame: [rows]}) with only frames that have a box."""
    by_frame, n_frames = defaultdict(list), 0
    with open(path) as f:
        for r in csv.DictReader(f):
            frame = int(r["frame"])
            n_frames = max(n_frames, frame + 1)
            if r["track_id"]:
                x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
                by_frame[frame].append(dict(pass_id=int(r["pass_id"]), at_edge=r["at_edge"] == "1",
                                            area=(x2 - x1) * (y2 - y1)))
    return n_frames, by_frame


def qc_video(path: Path) -> dict:
    n_frames, by_frame = read_tracks(path)
    frames = sorted(by_frame)
    # one entry per frame: the pass it belongs to, whether any box touches the edge, largest box
    main = {f: (by_frame[f][0]["pass_id"], any(r["at_edge"] for r in by_frame[f]),
                max(r["area"] for r in by_frame[f])) for f in frames}

    gap_frames = mid_breaks = id_switches = size_jumps = 0
    passes = defaultdict(list)
    for f in frames:
        passes[main[f][0]].append(f)
    # pass boundaries without a real gap are ID switches, not the cow vanishing
    switch_ends, switch_starts = set(), set()
    for a, b in zip(frames, frames[1:]):
        if main[a][0] != main[b][0] and b - a <= PASS_GAP_FRAMES:
            id_switches += 1
            switch_ends.add(a)
            switch_starts.add(b)

    for fs in passes.values():
        gap_frames += sum(b - a - 1 for a, b in zip(fs, fs[1:]))
        # boxes at the edge grow/shrink fast while the cow walks in or out, so only count inside ones
        size_jumps += sum(1 for a, b in zip(fs, fs[1:])
                          if b == a + 1 and not main[a][1] and not main[b][1]
                          and max(main[a][2], main[b][2]) > SIZE_JUMP * max(min(main[a][2], main[b][2]), 1))
        start, end = fs[0], fs[-1]
        mid_breaks += (start > 0 and not main[start][1] and start not in switch_starts) \
            + (end < n_frames - 1 and not main[end][1] and end not in switch_ends)

    multi_frames = sum(1 for f in frames if len(by_frame[f]) > 1)
    row = dict(frames=n_frames, cow_frames=len(frames), passes=len(passes), gap_frames=gap_frames,
               mid_breaks=mid_breaks, id_switches=id_switches, multi_frames=multi_frames, size_jumps=size_jumps)
    row["suspicion"] = (5 * mid_breaks + 3 * id_switches + 0.2 * gap_frames + 0.1 * multi_frames
                        + 0.5 * size_jumps + 50 * (not frames))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir", type=Path, help="tree with <stem>_tracks.csv files")
    args = ap.parse_args()

    rows = []
    for path in sorted(args.raw_dir.rglob("*_tracks.csv")):
        rel = path.relative_to(args.raw_dir)
        rows.append({"video": str(rel.with_name(rel.name.removesuffix("_tracks.csv"))), **qc_video(path)})
    rows.sort(key=lambda r: -r["suspicion"])

    out = args.raw_dir / "qc.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=QC_COLUMNS)
        writer.writeheader()
        writer.writerows({**r, "suspicion": round(r["suspicion"], 1)} for r in rows)

    n = len(rows)
    print(f"{n} videos -> {out}")
    for col in QC_COLUMNS[4:]:
        hit = sum(1 for r in rows if r[col] > (1 if col == "passes" else 0))
        print(f"  {col:<13} {'>1' if col == 'passes' else '>0'}: {hit:4d} videos ({hit / max(n, 1):.0%})")
    print(f"  no box at all:      {sum(1 for r in rows if not r['cow_frames'])} videos")
    print(f"  clean (no flags):   {sum(1 for r in rows if r['suspicion'] == 0)} videos")


if __name__ == "__main__":
    main()
