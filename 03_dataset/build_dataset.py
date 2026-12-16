"""
Builds the final dataset from the reviewed boxes (gt_review.py).

    python build_dataset.py clips | encode | finalize | split | export [options]

clips: labels every video static or handheld from its camera motion (below), keeps one main box per frame (the
    largest), removes boxes within EDGE_PX of the picture edge in static videos, cuts the rest into clips (gaps up
    to MAX_GAP frames are bridged by interpolating the box, other gaps start a new clip), drops clips under
    MIN_CLIP_FRAMES and labels each clip side or front_back from its box shape.
    Writes final_dataset/clips.csv and video_labels.csv.
    Camera motion: dense optical flow (Farneback) in the two top corners over MOTION_WINDOWS windows of 25 frames.
    Per frame pair and corner: median flow length over textured pixels only (a flat sky has no flow even when the
    camera shakes). A cow passing through one corner must not look like camera motion, so the two corners are
    combined with min(), and the windows with the median. Cached per video in final_dataset/camera_motion.csv, so
    a rerun only measures new videos.
encode: cuts the clips with ffmpeg to final_dataset/videos/<dataset>/<folder>/<stem>_sNN.mp4 (CPU, resumable,
    frame-exact). Boxes in clip coordinates come from finalize.
finalize: extends the boxes by BOX_GROWTH and writes one final_dataset/bboxes/.../<clip>.csv per clip
    (frame, source_frame, x1, y1, x2, y2, interpolated, n_boxes, multi_cow).
split: maps labels (--map), optionally evens out the classes (--balance-induced) and splits by cow into
    train/val/test (--train 0.8 = train+val, --val 0.1 of all moved to val): final_dataset/dataset.csv.
export: hardlinks the used clips and box CSVs into ../cow_lameness_dataset/{train,val,test}/{control,lame}/ with
    metadata.csv and README.md (after encode and finalize).
"""

import argparse
import csv
import json
import os
import pickle
import random
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path

# one decoding thread per worker; must be set before OpenCV is imported
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
import cv2
import numpy as np

import gt_review as gt_review

OUT = gt_review.OUT
STATIC_MAX_MOTION = 0.18  # px/frame in the top corners, median of the windows
STATIC_MAX_PEAK = 0.5     # and in the worst window: a mobile camera can stand still for a while
EDGE_PX = 30
MAX_GAP = 5
MIN_CLIP_FRAMES = 50      # 2 s, about two strides
BOX_GROWTH = 0.05         # width and height, around the centre
SIDE_MIN_RATIO = 1.0      # median box w/h; side view about 1.7, front/back about 0.5
VIEW_UNSURE = (0.8, 1.2)  # mostly oblique corridor shots: the side/front_back label is a coin flip here
EDGE_TOUCH = 8            # boxes this close to the edge are cut off, so their shape says nothing
FPS = 25
# camera motion (static/handheld)
MOTION_WINDOWS, WINDOW_FRAMES = 3, 25
ROI_W, ROI_H = 320, 200   # in the original 1920x1080 picture; halved before the flow
GRAD_MIN = 12             # Sobel magnitude that counts as texture (on the halved picture)
MIN_TEXTURE = 0.02        # share of textured pixels a corner needs to be usable


def sources() -> dict:
    """Manifest row of every video (its original source file), keyed by the video name without .mp4."""
    source_rows = {}
    for folder in gt_review.RAW:
        with open(gt_review.ROOT / folder / "manifest.csv") as file:
            for row in csv.DictReader(file):
                source_rows[row["new_file"].removesuffix(".mp4")] = row
    return source_rows


def bounds_of(video: str) -> tuple:
    """Picture area of a video without black bars: the brightest of 5 frames, columns / rows above 20.

    Args:
        video (str): video name without .mp4

    Returns:
        tuple: (video, (x1, y1, x2, y2), width, height)
    """
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(str(gt_review.ROOT / f"{video}.mp4"))
    num_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    brightest = None
    for index in np.linspace(0, max(num_frames - 1, 0), 5).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, image = capture.read()
        if ok:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if brightest is None:
                brightest = gray
            else:
                brightest = np.maximum(brightest, gray)
    capture.release()

    columns = np.nonzero(brightest.max(axis=0) > 20)[0]
    rows = np.nonzero(brightest.max(axis=1) > 20)[0]
    picture = (int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1)
    return video, picture, brightest.shape[1], brightest.shape[0]


def picture_bounds(videos: list[str], workers: int) -> dict:
    """Picture area of every video, cached in OUT/picture_bounds.json: {video: [x1, y1, x2, y2, width, height]}."""
    path = OUT / "picture_bounds.json"
    if path.exists():
        known = json.loads(path.read_text())
    else:
        known = {}
    todo = [video for video in videos if video not in known]
    with ProcessPoolExecutor(workers) as executor:
        for video, picture, width, height in executor.map(bounds_of, todo, chunksize=8):
            known[video] = [*picture, width, height]
    path.write_text(json.dumps(known))
    return known


def view_ratio(boxes: np.ndarray, bounds) -> float:
    """Median width / height of the boxes, of those not touching the picture edge if there are at least 10."""
    whole = ((boxes[:, 0] > bounds[0] + EDGE_TOUCH) & (boxes[:, 1] > bounds[1] + EDGE_TOUCH)
             & (boxes[:, 2] < bounds[2] - EDGE_TOUCH) & (boxes[:, 3] < bounds[3] - EDGE_TOUCH))
    if whole.sum() >= 10:
        used = boxes[whole]
    else:
        used = boxes
    return float(np.median((used[:, 2] - used[:, 0]) / (used[:, 3] - used[:, 1])))


def picture_x_bounds(gray: np.ndarray) -> tuple[int, int]:
    """Left and right end of the picture, skipping black pillarbox bars."""
    columns = np.flatnonzero(gray.mean(axis=0) > 20)
    if len(columns):
        return int(columns[0]), int(columns[-1]) + 1
    return 0, gray.shape[1]


def window_motion(capture, start: int, num_frames: int) -> float | None:
    """Camera motion in one window of WINDOW_FRAMES frames.

    Args:
        capture: the opened video
        start (int): first frame of the window
        num_frames (int): frames of the video

    Returns:
        float | None: px/frame in the original picture, the smaller of the two top corners; None if no corner
            had enough texture
    """
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, frame = capture.read()
    if not ok:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    left, right = picture_x_bounds(gray)
    corners = [(left, left + ROI_W), (right - ROI_W, right)]

    def corner_crop(image: np.ndarray, corner: tuple) -> np.ndarray:
        """The top corner region, halved."""
        return cv2.resize(image[8:8 + ROI_H, corner[0]:corner[1]], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

    previous = [corner_crop(gray, corner) for corner in corners]
    per_corner = [[], []]
    for _ in range(min(WINDOW_FRAMES - 1, num_frames - start - 1)):
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for index, corner in enumerate(corners):
            current = corner_crop(gray, corner)
            gradient_x = cv2.Sobel(previous[index], cv2.CV_32F, 1, 0)
            gradient_y = cv2.Sobel(previous[index], cv2.CV_32F, 0, 1)
            textured = np.hypot(gradient_x, gradient_y) > GRAD_MIN
            if textured.mean() >= MIN_TEXTURE:
                flow = cv2.calcOpticalFlowFarneback(previous[index], current, None, 0.5, 3, 21, 2, 5, 1.1, 0)
                per_corner[index].append(float(np.median(np.hypot(flow[..., 0], flow[..., 1])[textured])))
            previous[index] = current

    # x2: back to the original pixels per frame
    values = [np.mean(corner_values) * 2 for corner_values in per_corner if corner_values]
    if values:
        return min(values)
    return None


def measure_motion(rel: str) -> dict:
    """Camera motion of one video: the median and the maximum over the windows.

    Args:
        rel (str): video path relative to the project folder

    Returns:
        dict: video, frames, motion_px, motion_max ("" if no window could be measured), windows
    """
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(str(gt_review.ROOT / rel))
    num_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    starts = [int(position * max(num_frames - WINDOW_FRAMES, 0)) for position in (0.1, 0.5, 0.9)][:MOTION_WINDOWS]
    motions = [window_motion(capture, start, num_frames) for start in starts]
    capture.release()

    motions = [motion for motion in motions if motion is not None]
    if motions:
        motion_px = round(float(np.median(motions)), 3)
        motion_max = round(max(motions), 3)
    else:
        motion_px = ""
        motion_max = ""
    return dict(video=rel.removesuffix(".mp4"), frames=num_frames, motion_px=motion_px, motion_max=motion_max,
                windows=len(motions))


def camera_motions(videos: list[str], workers: int) -> dict:
    """Camera motion of every video, measured once and cached in OUT/camera_motion.csv."""
    path = OUT / "camera_motion.csv"
    known = {}
    if path.exists():
        with open(path) as file:
            known = {row["video"]: row for row in csv.DictReader(file)}
    todo = [video for video in videos if video not in known]
    if todo:
        with ProcessPoolExecutor(workers) as executor:
            for count, row in enumerate(executor.map(measure_motion, [f"{video}.mp4" for video in todo], chunksize=4), 1):
                known[row["video"]] = row
                if count % 100 == 0:
                    print("camera motion", count, len(todo), flush=True)
        with open(path, "w", newline="") as file:
            writer = csv.DictWriter(file, ["video", "frames", "motion_px", "motion_max", "windows"])
            writer.writeheader()
            writer.writerows(known[video] for video in sorted(known))
        # read back, so new and cached values are the same strings
        with open(path) as file:
            known = {row["video"]: row for row in csv.DictReader(file)}
    return known


def video_clips(boxes: dict, camera: str, bounds: list, stats: defaultdict) -> list[dict]:
    """Cuts one video into clips (see the top of the file).

    Args:
        boxes (dict): {frame: [boxes]} reviewed boxes
        camera (str): static or handheld
        bounds (list): picture area [x1, y1, x2, y2, width, height]
        stats (defaultdict): counters, updated

    Returns:
        list[dict]: per clip: start_frame, end_frame and rows (frame, x1, y1, x2, y2, interpolated, n_boxes)
    """
    picture_x1, picture_y1, picture_x2, picture_y2, _, _ = bounds
    # one main box per frame: the largest
    kept = {}
    num_boxes = {}
    for frame, frame_boxes in boxes.items():
        frame_boxes = np.array(frame_boxes)
        areas = (frame_boxes[:, 2] - frame_boxes[:, 0]) * (frame_boxes[:, 3] - frame_boxes[:, 1])
        kept[frame] = frame_boxes[areas.argmax()]
        num_boxes[frame] = len(frame_boxes)
    stats["frames_with_box"] += len(kept)

    # static camera: a box near the picture edge means the cow is partly out of view
    if camera == "static":
        drop = []
        for frame, box in kept.items():
            sides = [box[0] < picture_x1 + EDGE_PX, box[1] < picture_y1 + EDGE_PX,
                     box[2] > picture_x2 - EDGE_PX, box[3] > picture_y2 - EDGE_PX]
            if any(sides):
                drop.append(frame)
                for name, touches in zip(("left", "top", "right", "bottom"), sides):
                    stats["edge_" + name] += touches
        for frame in drop:
            del kept[frame]
        stats["frames_removed_edge"] += len(drop)

    # runs of frames with gaps of at most MAX_GAP
    frames = sorted(kept)
    if frames:
        groups = np.split(np.array(frames), np.flatnonzero(np.diff(frames) > MAX_GAP + 1) + 1)
    else:
        groups = []

    clips = []
    for group in groups:
        group = group.tolist()
        if group[-1] - group[0] + 1 < MIN_CLIP_FRAMES:
            stats["frames_removed_short"] += len(group)
            stats["clips_too_short"] += 1
            continue
        rows = []
        for frame in range(group[0], group[-1] + 1):
            if frame in kept:
                box = kept[frame]
                interpolated = 0
            else:
                # linear between the nearest boxes before and after
                before = max(other for other in group if other < frame)
                after = min(other for other in group if other > frame)
                box = kept[before] + (kept[after] - kept[before]) * (frame - before) / (after - before)
                interpolated = 1
                stats["frames_interpolated"] += 1
            rows.append((frame, *box, interpolated, num_boxes.get(frame, 0)))
        clips.append(dict(start_frame=group[0], end_frame=group[-1], rows=rows))
    return clips


def side_or_front_back(ratio: float) -> str:
    """View from the median box aspect ratio."""
    if ratio >= SIDE_MIN_RATIO:
        return "side"
    return "front_back"


def make_clips(args: argparse.Namespace):
    """The clips subcommand: writes clips.pkl, clips.csv and video_labels.csv."""
    final = gt_review.final_boxes()
    source_rows = sources()
    motion = camera_motions(sorted(final), args.workers)
    bounds = picture_bounds(sorted(final), args.workers)
    clips = []
    video_labels = []
    stats = defaultdict(int)

    for video, (_, boxes) in sorted(final.items()):
        dataset = gt_review.DATASETS[video.split("/", 1)[0]]
        folder, stem = video.split("/")[1:]
        motion_px = motion[video]["motion_px"]
        if motion_px != "" and float(motion_px) < STATIC_MAX_MOTION and float(motion[video]["motion_max"]) < STATIC_MAX_PEAK:
            camera = "static"
        else:
            camera = "handheld"
        picture_x1, _, picture_x2, _, width, height = bounds[video]

        video_boxes = []
        clip_index = 0
        for clip in video_clips(boxes, camera, bounds[video], stats):
            rows = clip["rows"]
            clip_boxes = np.array([row[1:5] for row in rows])
            ratio = view_ratio(clip_boxes, bounds[video])
            video_boxes.append(clip_boxes)
            clips.append(dict(clip=f"{stem}_s{clip_index:02d}", dataset=dataset, folder=folder, cow_id=int(stem.split("_")[1]),
                              video=video, source_file=source_rows[video]["source_file"], review=None,
                              start_frame=clip["start_frame"], end_frame=clip["end_frame"], frames=len(rows),
                              duration_s=round(len(rows) / FPS, 2), camera=camera, motion_px=motion_px,
                              view=side_or_front_back(ratio), box_ratio=round(ratio, 3), width=width, height=height,
                              boxes=rows))
            clip_index += 1

        # the view of the whole video, from all its clips' boxes
        if video_boxes:
            video_ratio = view_ratio(np.vstack(video_boxes), bounds[video])
            view = side_or_front_back(video_ratio)
            box_ratio = round(video_ratio, 3)
        else:
            view = ""
            box_ratio = ""
        video_labels.append(dict(video=video, dataset=dataset, folder=folder, camera=camera, motion_px=motion_px,
                                 view=view, box_ratio=box_ratio, clips=clip_index,
                                 picture_x1=picture_x1, picture_x2=picture_x2))

    # which box source was chosen in the review
    decisions = {}
    with open(OUT / "review_decisions.csv") as file:
        for row in csv.DictReader(file):
            decisions[row["video"]] = row["final_source"]
    for clip in clips:
        clip["review"] = decisions[clip["video"]]

    with open(OUT / "clips.pkl", "wb") as file:
        pickle.dump(clips, file)
    columns = [key for key in clips[0] if key != "boxes"]
    with open(OUT / "clips.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(clips)
    with open(OUT / "video_labels.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, video_labels[0].keys())
        writer.writeheader()
        writer.writerows(video_labels)

    for key in sorted(stats):
        print(key, stats[key])
    print(len(clips), "clips,", sum(clip["frames"] for clip in clips), "frames")


def encode_one(clip: dict) -> int:
    """Cuts one clip with ffmpeg (frame-exact); returns its frames, 0 if it was already encoded."""
    out = OUT / "videos" / clip["dataset"] / clip["folder"] / f"{clip['clip']}.mp4"
    if out.exists():
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.stem + ".tmp.mp4")
    subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-y", "-ss", f"{clip['start_frame'] / FPS:.3f}",
                    "-i", str(gt_review.ROOT / f"{clip['video']}.mp4"), "-frames:v", str(clip["frames"]), "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
                    "-threads", "3", "-movflags", "+faststart", str(temporary)], check=True)
    temporary.replace(out)
    return clip["frames"]


def encode(args: argparse.Namespace):
    """The encode subcommand (--limit N: a random sample of N clips)."""
    clips = pickle.loads((OUT / "clips.pkl").read_bytes())
    if args.limit:
        clips = random.Random(0).sample(clips, args.limit)
    num_frames = 0
    with ThreadPoolExecutor(args.workers) as executor:
        for count, frames in enumerate(executor.map(encode_one, clips), 1):
            num_frames += frames
            if count % 100 == 0:
                print(count, len(clips), num_frames, flush=True)
    print("encoded", num_frames, "frames")


def finalize(args: argparse.Namespace):
    """The finalize subcommand: one box CSV per clip, boxes grown by BOX_GROWTH and clamped to the frame."""
    clips = pickle.loads((OUT / "clips.pkl").read_bytes())
    multi_cow = defaultdict(set)
    path = OUT / "multi_cow_frames.csv"
    if path.exists():
        with open(path) as file:
            for row in csv.DictReader(file):
                multi_cow[row["video"]].add(int(row["frame"]))
    else:
        print("WARNING: no multi_cow_frames.csv yet, multi_cow columns are all 0")

    for clip in clips:
        folder = OUT / "bboxes" / clip["dataset"] / clip["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / f"{clip['clip']}.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["frame", "source_frame", "x1", "y1", "x2", "y2", "interpolated", "n_boxes", "multi_cow"])
            for index, (frame, x1, y1, x2, y2, interpolated, num_boxes) in enumerate(clip["boxes"]):
                grow_x = (x2 - x1) * BOX_GROWTH / 2
                grow_y = (y2 - y1) * BOX_GROWTH / 2
                writer.writerow([index, frame, round(max(x1 - grow_x, 0), 1), round(max(y1 - grow_y, 0), 1),
                                 round(min(x2 + grow_x, clip["width"]), 1), round(min(y2 + grow_y, clip["height"]), 1),
                                 interpolated, num_boxes, int(frame in multi_cow[clip["video"]])])
    print("bbox CSVs written")


def pick_cows(cows: list, duration: dict, fraction: float, rng: random.Random, trials: int) -> set | None:
    """Random search for a set of cows holding about `fraction` of control and of lame (and of each
    dataset x label cell), every cell non-empty.

    Args:
        cows (list): the cows to choose from
        duration (dict): {cow: seconds of [clinical control, clinical lame, induced control, induced lame]}
        fraction (float): wanted share
        rng (random.Random): generator of the samples
        trials (int): random sets tried

    Returns:
        set | None: the best set found
    """
    total = sum(duration[cow] for cow in cows)
    num_picked = round(len(cows) * fraction)
    best = None
    best_cost = 1e9
    for _ in range(trials):
        picked = rng.sample(cows, num_picked)
        picked_duration = sum(duration[cow] for cow in picked)
        picked_control = picked_duration[0] + picked_duration[2]
        picked_lame = picked_duration[1] + picked_duration[3]
        total_control = total[0] + total[2]
        total_lame = total[1] + total[3]
        cost = (abs(picked_control / total_control - fraction) + abs(picked_lame / total_lame - fraction)
                + 0.25 * float(np.abs(picked_duration / total - fraction).sum()))
        if picked_duration.min() > 0 and cost < best_cost:
            best = set(picked)
            best_cost = cost
    return best


def split(args: argparse.Namespace):
    """The split subcommand: labels, optional class balance and the split by cow -> dataset.csv."""
    clips = pickle.loads((OUT / "clips.pkl").read_bytes())
    mapping = dict(pair.split("=") for pair in args.map.split(","))
    rows = []
    for clip in clips:
        row = {key: value for key, value in clip.items() if key != "boxes"}
        if clip["dataset"] == "induced":
            row["severity"] = clip["folder"]
            row["label"] = mapping.get(clip["folder"], clip["folder"])
        else:
            row["severity"] = ""
            row["label"] = clip["folder"]
        row["view_certain"] = int(not VIEW_UNSURE[0] <= clip["box_ratio"] < VIEW_UNSURE[1])
        if row["label"] == "drop":
            row["excluded"] = "not_mapped"
        else:
            row["excluded"] = ""
        rows.append(row)

    # drops random induced clips of the bigger class until control and lame are equally long
    if args.balance_induced:
        def seconds(label: str) -> float:
            return sum(row["duration_s"] for row in rows if not row["excluded"] and row["label"] == label)

        excess = seconds("lame") - seconds("control")
        if excess > 0:
            bigger = "lame"
        else:
            bigger = "control"
        pool = [row for row in rows if not row["excluded"] and row["dataset"] == "induced" and row["label"] == bigger]
        random.Random(args.seed).shuffle(pool)
        removed = 0.0
        for row in pool:
            if removed >= abs(excess):
                break
            row["excluded"] = "balance"
            removed += row["duration_s"]

    used = [row for row in rows if not row["excluded"]]
    cows = sorted({row["cow_id"] for row in used})
    # seconds per cow: clinical control / lame, induced control / lame
    duration = defaultdict(lambda: np.zeros(4))
    for row in used:
        duration[row["cow_id"]][2 * (row["dataset"] == "induced") + int(row["label"] == "lame")] += row["duration_s"]

    rng = random.Random(args.seed)
    test_cows = pick_cows(cows, duration, 1 - args.train, rng, args.trials)
    rest = [cow for cow in cows if cow not in test_cows]
    if args.val:
        val_cows = pick_cows(rest, duration, args.val / args.train, rng, args.trials)
    else:
        val_cows = set()
    for row in rows:
        if row["excluded"]:
            row["split"] = ""
        elif row["cow_id"] in test_cows:
            row["split"] = "test"
        elif row["cow_id"] in val_cows:
            row["split"] = "val"
        else:
            row["split"] = "train"

    with open(OUT / "dataset.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    split_seconds = defaultdict(float)
    for row in used:
        split_seconds[row["split"], row["label"]] += row["duration_s"]
    print("cows", len(cows), "test cows", len(test_cows), sorted(test_cows), "val cows", len(val_cows), sorted(val_cows),
          "excluded clips", len(rows) - len(used))
    dataset_seconds = defaultdict(float)
    for row in used:
        dataset_seconds[row["dataset"], row["split"], row["label"]] += row["duration_s"]
    print({key: round(value / 3600, 2) for key, value in sorted(dataset_seconds.items())})
    for key in sorted(split_seconds):
        print(key, round(split_seconds[key] / 3600, 2), "h")


META = ["clip", "split", "label", "cow_id", "source", "camera", "view", "view_certain", "frames", "duration_s",
        "fps", "width", "height", "multi_cow_frames", "source_video", "start_frame", "end_frame"]


def export(args: argparse.Namespace):
    """Hardlinks the used clips into DEST/{train,val,test}/{control,lame}/<clip>.mp4 + <clip>.csv and writes
    DEST/metadata.csv and README.md. Excluded clips are left out; the severity is not exported."""
    dest = Path(args.dest)
    with open(OUT / "dataset.csv") as file:
        rows = [row for row in csv.DictReader(file) if row["split"]]
    names = [row["clip"] for row in rows]
    assert len(set(names)) == len(names), "clip names not unique"
    missing = [row["clip"] for row in rows
               if not (OUT / "videos" / row["dataset"] / row["folder"] / f"{row['clip']}.mp4").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} clips not encoded yet, e.g. {missing[:3]}")
    if dest.exists():
        raise SystemExit(f"{dest} exists, remove it first")

    meta = []
    for row in rows:
        folder = dest / row["split"] / row["label"]
        folder.mkdir(parents=True, exist_ok=True)
        video = OUT / "videos" / row["dataset"] / row["folder"] / f"{row['clip']}.mp4"
        box_file = OUT / "bboxes" / row["dataset"] / row["folder"] / f"{row['clip']}.csv"
        os.link(video, folder / video.name)
        os.link(box_file, folder / box_file.name)
        with open(box_file) as file:
            multi_cow_frames = sum(int(box["multi_cow"]) for box in csv.DictReader(file))
        meta.append(dict(clip=row["clip"], split=row["split"], label=row["label"], cow_id=row["cow_id"],
                         source=row["dataset"], camera=row["camera"], view=row["view"],
                         view_certain=row["view_certain"], frames=row["frames"], duration_s=row["duration_s"],
                         fps=FPS, width=row["width"], height=row["height"], multi_cow_frames=multi_cow_frames,
                         source_video=row["video"], start_frame=row["start_frame"], end_frame=row["end_frame"]))
    meta.sort(key=lambda clip: (clip["split"], clip["label"], clip["clip"]))
    with open(dest / "metadata.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, META)
        writer.writeheader()
        writer.writerows(meta)

    # clips, hours and cows per split and label
    totals = defaultdict(lambda: [0, 0.0, set()])
    for clip in meta:
        total = totals[clip["split"], clip["label"]]
        total[0] += 1
        total[1] += float(clip["duration_s"]) / 3600
        total[2].add(clip["cow_id"])
    table = "\n".join(f"| {split_name} | {label} | {num_clips} | {hours:.2f} | {len(cow_ids)} |"
                      for (split_name, label), (num_clips, hours, cow_ids) in sorted(totals.items()))
    (dest / "README.md").write_text(README.format(table=table, n=len(meta), cows=len({clip["cow_id"] for clip in meta})))
    for key in sorted(totals):
        print(key, totals[key][0], "clips", round(totals[key][1], 2), "h", len(totals[key][2]), "cows")


README = """# Cow lameness dataset

{n} clips of walking cows from {cows} cows, labelled control or lame. Layout:

    {{train,val,test}}/{{control,lame}}/<clip>.mp4   the clip (H.264, 25 fps, no audio)
    {{train,val,test}}/{{control,lame}}/<clip>.csv   one bounding box per clip frame
    metadata.csv                                  one row per clip

| split | label | clips | hours | cows |
|---|---|---:|---:|---:|
{table}

## Sources and labels

- `clinical`: cows filed as control or lame in the clinical source dataset.
- `induced`: cows with induced lameness, scored 0-4. Score 0 is `control`, scores 1-4 are `lame`
  (the clinical lame group also holds mild cases, so score 1 counts as lame).
- Induced lame clips were dropped at random (seed 0) so that control and lame are equally long.

## Split

By cow: every cow is in exactly one split. About 70/10/20 % of the hours in train/val/test, chosen so that each split holds
the same share of control and of lame, and of clinical and induced. Within each split control and
lame are equally long.

## Clips

Videos are 25 fps. A clip is a stretch of one video in which the cow has a box in every frame.
Gaps of up to 5 frames are bridged by interpolating the box (`interpolated` = 1), longer gaps start
a new clip, and clips under 50 frames (2 s) are dropped. In videos from a static camera, frames in
which the box comes within 30 px of the picture edge (cow partly out of view) are removed first;
handheld videos are kept as they are. `camera` is static/handheld from optical flow in the top
corners; `view` is side or front_back from the median box aspect ratio (`view_certain` = 0 when the
ratio is close to the boundary).

## Boxes

`<clip>.csv` columns: `frame` (0-based clip frame), `source_frame` (frame in the source video),
`x1,y1,x2,y2` (pixels, clip resolution, grown 5 % in width and height around the centre and clamped
to the frame), `interpolated`, `n_boxes` (cow boxes annotated in that frame), `multi_cow` (1 when
another cow is visible). Boxes were made with SAM 3 and reviewed/corrected by hand in CVAT. Some
videos have black pillarbox bars baked into the frame; box coordinates include them.

## metadata.csv

`clip, split, label, cow_id, source (clinical/induced), camera, view, view_certain, frames,
duration_s, fps, width, height, multi_cow_frames, source_video, start_frame, end_frame`
(`source_video`, `start_frame`, `end_frame`: where the clip was cut from, inclusive frames).
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("cmd", choices=["clips", "encode", "finalize", "split", "export"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--map", default="0=control,1=lame,2=lame,3=lame,4=lame")
    parser.add_argument("--balance-induced", action="store_true", help="split: drop random induced clips for a 50/50 balance")
    parser.add_argument("--train", type=float, default=0.8, help="split: share of train+val (rest is test)")
    parser.add_argument("--val", type=float, default=0.1, help="split: share of all data moved from train to val")
    parser.add_argument("--dest", default=str(gt_review.ROOT / "cow_lameness_dataset"), help="export: output folder")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=200000)
    args = parser.parse_args()
    commands = {"clips": make_clips, "encode": encode, "finalize": finalize, "split": split, "export": export}
    commands[args.cmd](args)
