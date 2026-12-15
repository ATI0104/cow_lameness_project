"""
Cow crop videos for end-to-end fine-tuning (lameness_finetune.py).

    python lameness_crops.py [--dataset ../cow_lameness_dataset] [--out ../lameness_crops/s720] [--workers 12]

The same square crop as lameness_features.py (side max(w, h) of the 5 %-grown box, black outside the picture),
resized to SIZE (default 720 = 45x45 patches of 16; median crop side: all 798, static 454, handheld 1106 px) and
encoded as small H.264 videos with a short GOP (keyframe every 16 frames, cheap random seeks). Decoding 1080p clips
during training would starve the GPU; these decode at thousands of frames/s.

Writes OUT/<split>/<label>/<clip>.mp4 (one frame per box row, so frame k = box row k) and copies metadata.csv.
Resumable (skips clips already written). Needs ffmpeg on PATH.
"""

import argparse
import csv
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# one decoding thread per clip; must be set before OpenCV is imported
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def crop(image: np.ndarray, box, size: int) -> np.ndarray:
    """Square crop of one BGR frame, as lameness_features.crops (a whole 720 px clip in RAM is GBs).

    Args:
        image (np.ndarray): BGR frame
        box: (x1, y1, x2, y2) in frame pixels
        size (int): output side in pixels

    Returns:
        np.ndarray: [size, size, 3] BGR crop; black where the square leaves the picture
    """
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    longer_side = max(x2 - x1, y2 - y1)
    left = int(round(center_x - longer_side / 2))
    top = int(round(center_y - longer_side / 2))
    side = max(int(round(longer_side)), 1)
    height, width = image.shape[:2]

    square = np.zeros((side, side, 3), np.uint8)
    # the part of the square inside the picture
    inside_x1 = max(left, 0)
    inside_y1 = max(top, 0)
    inside_x2 = min(left + side, width)
    inside_y2 = min(top + side, height)
    if inside_x2 > inside_x1 and inside_y2 > inside_y1:
        square[inside_y1 - top:inside_y2 - top, inside_x1 - left:inside_x2 - left] = image[inside_y1:inside_y2, inside_x1:inside_x2]
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)


def one(job: tuple) -> int:
    """Encodes the crop video of one clip.

    Args:
        job (tuple): (source video, output video, crop size)

    Returns:
        int: frames encoded (0 if the output already existed)
    """
    source, out, size = job
    if out.exists():
        return 0
    # one process per clip already: OpenCV's own threads would only oversubscribe the CPU
    cv2.setNumThreads(1)
    with open(source.with_suffix(".csv")) as file:
        boxes = [[float(box[column]) for column in ("x1", "y1", "x2", "y2")] for box in csv.DictReader(file)]

    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.stem + ".tmp.mp4")
    encoder = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size}x{size}",
                                "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-g", "16",
                                "-pix_fmt", "yuv420p", "-threads", "1", "-movflags", "+faststart", str(temporary)],
                               stdin=subprocess.PIPE)
    capture = cv2.VideoCapture(str(source))
    for index, box in enumerate(boxes):
        ok, image = capture.read()
        if not ok:
            encoder.kill()
            raise RuntimeError(f"{source}: only {index} of {len(boxes)} frames")
        encoder.stdin.write(crop(image, box, size).tobytes())
    capture.release()
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError(f"ffmpeg failed on {source}")

    # the crop video must have exactly one frame per box row
    capture = cv2.VideoCapture(str(temporary))
    num_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if num_frames != len(boxes):
        raise RuntimeError(f"{source}: {num_frames} frames written, {len(boxes)} boxes")
    temporary.rename(out)
    return len(boxes)


def main(args: argparse.Namespace):
    """Encodes the crop videos of every clip of the dataset in parallel."""
    dataset = Path(args.dataset)
    out = Path(args.out)
    with open(dataset / "metadata.csv") as file:
        rows = list(csv.DictReader(file))
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(dataset / "metadata.csv", out / "metadata.csv")

    jobs = [(dataset / row["split"] / row["label"] / f"{row['clip']}.mp4",
             out / row["split"] / row["label"] / f"{row['clip']}.mp4", args.size) for row in rows]
    num_frames = 0
    with ProcessPoolExecutor(args.workers) as executor:
        for count, frames in enumerate(executor.map(one, jobs, chunksize=4), 1):
            num_frames += frames
            if count % 200 == 0:
                print(count, len(jobs), num_frames, "frames", flush=True)
    print("done:", len(jobs), "clips,", num_frames, "frames encoded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--dataset", default=ROOT / "cow_lameness_dataset", type=Path)
    parser.add_argument("--out", default=ROOT / "lameness_crops" / "s720", type=Path)
    parser.add_argument("--size", type=int, default=720)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    main(args)
