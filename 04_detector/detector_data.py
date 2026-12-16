"""
Frames and boxes for training a cow detector (RF-DETR / YOLO), from the exported dataset.

    python detector_data.py [--step 20] [--size 1024] [--out ../detector_data/coco]

Takes every STEP-th frame of every used clip (cow_lameness_dataset/metadata.csv, so the same train/val/test cows)
and its tight box. Skipped: frames flagged multi_cow (other cows are visible but have no box, so they would be
taught as background), frames with several boxes and interpolated boxes. Images are saved as JPEG with the long
side scaled to SIZE.

Writes Roboflow-style COCO: OUT/{train,valid,test}/<clip>_fNNNNN.jpg + _annotations.coco.json (one category
"cow"), and OUT/frames.csv.
"""

import argparse
import csv
import json
import os
import pickle
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# one decoding thread per worker; must be set before OpenCV is imported
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
import cv2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "cow_lameness_dataset"
FD = ROOT / "final_dataset"
SPLIT_DIR = {"train": "train", "val": "valid", "test": "test"}


def work(job: tuple) -> list[dict]:
    """Saves the picked frames of one clip, scaled, with their scaled boxes.

    Args:
        job (tuple): (clip, split, label, [(frame, box)], size, output folder)

    Returns:
        list[dict]: one row per saved frame (file, split, clip, frame, width, height, box)
    """
    clip, split, label, picks, size, out = job
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(str(DS / split / label / f"{clip}.mp4"))
    wanted = {frame: box for frame, box in picks}
    rows = []
    frame = -1
    last = max(wanted)
    while frame < last:
        if not capture.grab():
            break
        frame += 1
        if frame not in wanted:
            continue
        ok, image = capture.retrieve()
        if not ok:
            break

        height, width = image.shape[:2]
        scale = min(size / max(width, height), 1.0)
        if scale < 1:
            image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        name = f"{clip}_f{frame:05d}.jpg"
        cv2.imwrite(str(Path(out) / SPLIT_DIR[split] / name), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        x1, y1, x2, y2 = (value * scale for value in wanted[frame])
        rows.append(dict(file=name, split=split, clip=clip, frame=frame, width=image.shape[1], height=image.shape[0],
                         x1=round(x1, 2), y1=round(y1, 2), x2=round(x2, 2), y2=round(y2, 2)))
    capture.release()
    return rows


def write_coco(rows: list[dict], path: Path):
    """Writes the frames of one split as a COCO annotation file with one category "cow"."""
    coco = dict(info={"description": "cow detector frames from cow_lameness_dataset"},
                categories=[{"id": 0, "name": "cow", "supercategory": "none"}], images=[], annotations=[])
    for index, row in enumerate(rows):
        coco["images"].append(dict(id=index, file_name=row["file"], width=row["width"], height=row["height"]))
        box_width = row["x2"] - row["x1"]
        box_height = row["y2"] - row["y1"]
        coco["annotations"].append(dict(id=index, image_id=index, category_id=0,
                                        bbox=[row["x1"], row["y1"], box_width, box_height],
                                        area=round(box_width * box_height, 2), iscrowd=0))
    path.write_text(json.dumps(coco))


def main(args: argparse.Namespace):
    """Picks the frames, saves them in parallel and writes the COCO files and frames.csv."""
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists, remove it first")
    with open(DS / "metadata.csv") as file:
        meta = {row["clip"]: row for row in csv.DictReader(file)}
    clips = {clip["clip"]: clip for clip in pickle.loads((FD / "clips.pkl").read_bytes()) if clip["clip"] in meta}
    assert len(clips) == len(meta), "clips.pkl and the export differ: rerun build_dataset.py export"
    multi_cow = defaultdict(set)
    with open(FD / "multi_cow_frames.csv") as file:
        for row in csv.DictReader(file):
            multi_cow[row["video"]].add(int(row["frame"]))
    for folder in SPLIT_DIR.values():
        (out / folder).mkdir(parents=True)

    jobs = []
    skipped = defaultdict(int)
    for name, clip in sorted(clips.items()):
        clip_meta = meta[name]
        picks = []
        # every step-th frame from a clip-specific offset
        for index in range(zlib.crc32(name.encode()) % args.step, len(clip["boxes"]), args.step):
            frame, x1, y1, x2, y2, interpolated, num_boxes = clip["boxes"][index]
            if frame in multi_cow[clip["video"]]:
                skipped["multi_cow"] += 1
            elif num_boxes > 1:
                skipped["several_boxes"] += 1
            elif interpolated:
                skipped["interpolated"] += 1
            else:
                picks.append((index, (x1, y1, x2, y2)))
        if picks:
            jobs.append((name, clip_meta["split"], clip_meta["label"], picks, args.size, str(out)))
    print(len(jobs), "clips", sum(len(job[3]) for job in jobs), "frames, skipped", dict(skipped), flush=True)

    rows = []
    with ProcessPoolExecutor(args.workers) as executor:
        for count, clip_rows in enumerate(executor.map(work, jobs, chunksize=4), 1):
            rows += clip_rows
            if count % 500 == 0:
                print(count, len(jobs), flush=True)

    for split, folder in SPLIT_DIR.items():
        split_rows = [row for row in rows if row["split"] == split]
        write_coco(split_rows, out / folder / "_annotations.coco.json")
        print(split, len(split_rows), "images")
    with open(out / "frames.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["split"], row["file"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--step", type=int, default=20)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", default=str(ROOT / "detector_data" / "coco"))
    args = parser.parse_args()
    main(args)
