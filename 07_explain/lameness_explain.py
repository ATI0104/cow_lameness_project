"""
What the end-to-end lameness classifier (lameness_finetune.py, DINOv3 + transformer head) looks at.

    ../.venv-rfdetr/bin/python lameness_explain.py tests [--split test] [--limit N]
    ../.venv-rfdetr/bin/python lameness_explain.py video [CLIP ...]
    ../.venv-rfdetr/bin/python lameness_explain.py [--run DIR] regions [--split test] [--limit N]
    ../.venv-rfdetr/bin/python lameness_explain.py [--run DIR] summary | groups | tests-merge | regions-summary

tests: on every test clip (default; or --split val), the clip probability under input changes, scored as clip
    AUC and mean change of the lame probability:
    time (embedded once, the frame features rearranged within each 16-frame window):
        shuffle      frames of a window in random order   -> does the order (motion) matter?
        reverse      frames backwards
        freeze       the window's middle frame repeated    -> appearance of a single frame only
    pixels (grey = the normalisation mean, i.e. zero input, re-embedded; each mask is the union over 8 embedded
    frames = half a window, so its moving outline can't carry the gait), regions from the DLC keypoints
    (../pose_keypoints_dlc, pose_dlc_dataset.py) mapped into the crop:
        background   everything but the cow (torso hull + thick limbs and head around the keypoints)
        cow          the cow itself (only the background left)
        head, back, tail, front_legs, hind_legs, hooves   discs on the part's keypoints + thick lines along
                     its skeleton edges
    Writes OUT/tests_<split>.csv (clip x condition probability, resumable) and prints the summary.

video: heat-map videos for chosen clips (default: confident and wrong test clips, side view; the maps are also
    saved as OUT/video/<clip>_maps.npz, --maps-only skips the mp4). Gradient x (activation - frame's mean patch)
    of the patch tokens entering the last DINOv3 block, towards the window's lame logit, averaged over the
    windows a frame is in. Red = pushes towards lame, blue = towards healthy, relative to the frame's average
    patch; colour scale per frame. Bottom strip: window probabilities over time and per-frame attribution.
    Writes OUT/video/<clip>.mp4.

regions: the same heat maps on every test clip, summed per body part (the region-level summary of SHIC-XE,
    Feighelstein et al. 2026, with the DLC keypoints instead of a 3D template). Each 16 px patch is split over
    disjoint regions by how much of it each covers, in this order of precedence: hooves, front_legs, hind_legs,
    head, tail, back (the part masks of tests), body (rest of the cow mask), background. Per clip and region:
    share of all |attribution| (abs_share), of the attribution towards lame (pos_share) and towards healthy
    (neg_share), and the mean area of the frame; enrichment = abs_share / area (1 = as much as its size).
    Writes OUT/regions_<split>.csv (resumable) and OUT/regions_summary_<split>.txt.

groups: clip AUC per condition, split by source x camera x view and by walking direction.
"""

import argparse
import csv
import json
import random
import subprocess
import cv2
import numpy as np
import torch
import lameness_finetune as LF  # sets the OpenCV decode options
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CROPS = ROOT / "lameness_crops" / "s720"
DS = ROOT / "cow_lameness_dataset"
KP = ROOT / "pose_keypoints_dlc"
RUN = ROOT / "runs" / "lameness_ft" / "dinov3_ft4_720"
OUT = ROOT / "runs" / "lameness_explain"
NAMES = ["nose", "eye", "head", "neck", "back_front", "back_mid", "back_rear", "tail", "elbow",
         "front_left_knee", "front_left_hoof", "front_right_knee", "front_right_hoof",
         "rear_right_knee", "rear_right_hoof", "rear_thigh", "rear_left_knee", "rear_left_hoof"]
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (4, 8), (8, 9), (9, 10), (8, 11), (11, 12),
         (6, 15), (15, 16), (16, 17), (15, 13), (13, 14)]
PARTS = {"head": [0, 1, 2, 3], "back": [4, 5, 6], "tail": [7], "front_legs": [8, 9, 10, 11, 12],
         "hind_legs": [13, 14, 15, 16, 17], "hooves": [10, 12, 14, 17]}
TORSO = [3, 4, 5, 6, 7, 8, 15, 9, 11, 13, 16]  # with the knees: covers the belly
GREY = (np.array([0.485, 0.456, 0.406]) * 255).round().astype(np.uint8)  # RGB: normalises to 0
TIME = ["shuffle", "reverse", "freeze"]
PIXEL = ["background", "cow"] + list(PARTS)
R_DISC, R_LINE = 0.06, 0.04  # fractions of the crop side (= the box's long side)
TESTS_COLUMNS = ["clip", "label", "source", "camera", "view", "condition", "prob", "area"]


def load_model(device: str) -> tuple:
    """Loads the fine-tuned model of RUN.

    Args:
        device (str): torch device

    Returns:
        tuple: (model in eval mode, its training arguments as a Namespace)
    """
    checkpoint = torch.load(RUN / "best.pt", map_location=device, weights_only=False)
    if "args" in checkpoint:
        model_args = Namespace(**checkpoint["args"])
    else:
        model_args = Namespace(**json.loads((RUN / "metrics.json").read_text())["args"])
    model = LF.Model(model_args).to(device)
    model.load_state_dict(checkpoint["state"], strict=False)
    return model.eval(), model_args


def crop_keypoints(row: dict, frame_indices: np.ndarray, size: int, kp_dir: Path = None) -> np.ndarray | None:
    """DLC keypoints of some frames of a clip in crop pixels (the crop of lameness_crops.crop).

    Args:
        row (dict): metadata row of the clip
        frame_indices (np.ndarray): frames of the clip
        size (int): crop size in pixels
        kp_dir (Path): keypoint folder; default ../pose_keypoints_dlc (our 18 points),
            ../pose_keypoints_sa39 = SuperAnimal's 39

    Returns:
        np.ndarray | None: (frames, K, 3) keypoints; None if they are not computed yet
    """
    path = (kp_dir or KP) / row["split"] / row["label"] / f"{row['clip']}.npy"
    if not path.exists():
        return None

    keypoints = np.load(path)[frame_indices].copy()
    with open(DS / row["split"] / row["label"] / f"{row['clip']}.csv") as file:
        boxes = list(csv.DictReader(file))
    for position, index in enumerate(frame_indices):
        box = boxes[index]
        x1, y1, x2, y2 = (float(box[column]) for column in ("x1", "y1", "x2", "y2"))
        # the square crop around the box centre, side = the longer box side
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        longer_side = max(x2 - x1, y2 - y1)
        crop_x = int(round(center_x - longer_side / 2))
        crop_y = int(round(center_y - longer_side / 2))
        side = max(int(round(longer_side)), 1)
        keypoints[position, :, 0] = (keypoints[position, :, 0] - crop_x) * size / side
        keypoints[position, :, 1] = (keypoints[position, :, 1] - crop_y) * size / side
    return keypoints


def part_mask(keypoints: np.ndarray, points: list[int], size: int, scale: float = 1.0) -> np.ndarray:
    """Mask of a body part: discs on its keypoints and thick lines along its skeleton edges.

    Args:
        keypoints (np.ndarray): [18, 3] keypoints of one frame in crop pixels
        points (list[int]): keypoints of the part
        size (int): crop size
        scale (float): multiplies the disc radius and the line width

    Returns:
        np.ndarray: [size, size] bool mask
    """
    mask = np.zeros((size, size), np.uint8)
    disc_radius = int(R_DISC * size * scale)
    line_half_width = int(R_LINE * size * scale)
    pixels = np.nan_to_num(keypoints[:, :2]).round().astype(int)
    for point in points:
        cv2.circle(mask, tuple(pixels[point]), disc_radius, 1, -1)
    for start, end in EDGES:
        if start in points and end in points:
            cv2.line(mask, tuple(pixels[start]), tuple(pixels[end]), 1, 2 * line_half_width)
    return mask.astype(bool)


def cow_mask(keypoints: np.ndarray, size: int) -> np.ndarray:
    """Mask of the whole cow: all parts drawn 1.5x thicker, plus the filled torso hull."""
    mask = part_mask(keypoints, list(range(18)), size, scale=1.5)
    hull = cv2.convexHull(np.nan_to_num(keypoints[TORSO, :2]).round().astype(np.int32))
    torso = np.zeros((size, size), np.uint8)
    cv2.fillConvexPoly(torso, hull, 1)
    return mask | torso.astype(bool)


def masked(frames: np.ndarray, keypoints: np.ndarray, condition: str, block: int = 8) -> tuple[np.ndarray, float]:
    """Greys out a region of the frames.

    The mask is the union over blocks of `block` embedded frames (half a window; windows start at multiples of
    it), so a moving mask can't pass on the legs' motion itself.

    Args:
        frames (np.ndarray): [n, S, S, 3] RGB crops
        keypoints (np.ndarray): [n, 18, 3] keypoints in crop pixels
        condition (str): one of PIXEL
        block (int): frames per mask

    Returns:
        tuple[np.ndarray, float]: the greyed frames and the mean greyed area
    """
    out = frames.copy()
    size = frames.shape[1]
    areas = []
    for block_start in range(0, len(frames), block):
        mask = np.zeros((size, size), bool)
        for index in range(block_start, min(block_start + block, len(frames))):
            if condition in ("background", "cow"):
                mask |= cow_mask(keypoints[index], size)
            else:
                mask |= part_mask(keypoints[index], PARTS[condition], size)
        if condition == "background":
            mask = ~mask
        out[block_start:block_start + block][:, mask] = GREY
        areas.append(mask.mean())
    return out, float(np.mean(areas))


@torch.no_grad()
def embed(model, frames: np.ndarray, model_args: Namespace, device: str) -> torch.Tensor:
    """DINOv3 features of every frame, in batches of model_args.eval_batch."""
    features = []
    for first in range(0, len(frames), model_args.eval_batch):
        batch = LF.to_input(torch.from_numpy(frames[first:first + model_args.eval_batch]), device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device != "cpu"):
            features.append(model.frames(batch).float())
    return torch.cat(features)


def windows(num_frames: int, window: int) -> list[int]:
    """Start frames of the windows (half-window step; one window if the clip is shorter)."""
    return list(range(0, max(1, num_frames - window + 1), max(1, window // 2)))


@torch.no_grad()
def window_probs(model, features: torch.Tensor, model_args: Namespace, device: str, how: str = "normal",
                 seed: int = 0) -> np.ndarray:
    """Probability of lame of every window, with the frame features rearranged by `how`.

    Args:
        model: the fine-tuned model
        features (torch.Tensor): [n, d] frame features from embed()
        model_args (Namespace): the run's arguments (window)
        device (str): torch device
        how (str): normal, shuffle, reverse or freeze
        seed (int): seed of the shuffle

    Returns:
        np.ndarray: one probability per window
    """
    num_frames = len(features)
    window = model_args.window
    starts = windows(num_frames, window)
    inputs = torch.zeros(len(starts), window, features.shape[1], device=device)
    mask = torch.zeros(len(starts), window, dtype=torch.bool, device=device)
    rng = random.Random(seed)

    for position, window_start in enumerate(starts):
        segment = features[window_start:window_start + window]
        length = len(segment)
        if how == "shuffle":
            segment = segment[torch.tensor(rng.sample(range(length), length))]
        elif how == "reverse":
            segment = segment.flip(0)
        elif how == "freeze":
            segment = segment[length // 2].expand(length, -1)
        inputs[position, :length] = segment
        mask[position, :length] = True
    return torch.sigmoid(model.head(inputs, mask)).cpu().numpy()


def auc(labels, probs) -> float:
    """ROC AUC (ties count half); nan if only one class is present."""
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    positives = probs[labels == 1]
    negatives = probs[labels == 0]
    if not len(positives) or not len(negatives):
        return float("nan")
    higher = (positives[:, None] > negatives[None]).mean()
    equal = (positives[:, None] == negatives[None]).mean()
    return float(higher + 0.5 * equal)


def tests(args: argparse.Namespace):
    """Runs the time and pixel tests on the clips of a split; resumable, optionally sharded."""
    device = "cuda"
    model, model_args = load_model(device)
    model_args.eval_batch = args.eval_batch

    with open(CROPS / "metadata.csv") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == args.split]
    # --limit: N clips spread over the list
    if args.limit:
        rows = rows[::max(1, len(rows) // args.limit)][:args.limit]

    main_path = OUT / f"tests_{args.split}.csv"
    results_path = main_path
    # --shard K/N: every N-th clip from K, in its own file (merged with tests-merge); skips what the main file has
    if args.shard:
        shard, num_shards = (int(part) for part in args.shard.split("/"))
        rows = rows[shard::num_shards]
        if args.reverse:
            reverse_tag = "r"
        else:
            reverse_tag = ""
        results_path = OUT / f"tests_{args.split}.shard{shard}of{num_shards}{reverse_tag}.csv"
    # from the end of the list: a second GPU can meet a forward run of the same shard halfway
    if args.reverse:
        rows = rows[::-1]
    lengths = LF.clip_lengths(rows, CROPS)
    OUT.mkdir(parents=True, exist_ok=True)

    done = set()
    for path in {main_path, results_path}:
        if path.exists():
            with open(path) as file:
                done |= {(result["clip"], result["condition"]) for result in csv.DictReader(file)}
    new = not results_path.exists()
    results_file = open(results_path, "a", newline="")
    writer = csv.DictWriter(results_file, TESTS_COLUMNS)
    if new:
        writer.writeheader()

    if args.conds:
        conditions = args.conds.split(",")
    else:
        conditions = ["normal"] + TIME + PIXEL
    assert set(conditions) <= {"normal", *TIME, *PIXEL}, conditions

    for count, row in enumerate(rows):
        if all((row["clip"], condition) in done for condition in conditions):
            continue

        frame_indices = np.arange(0, lengths[row["clip"]], model_args.stride)
        frames = LF.read_frames(CROPS / row["split"] / row["label"] / f"{row['clip']}.mp4", frame_indices, model_args.size)
        base = dict(clip=row["clip"], label=int(row["label"] == "lame"), source=row["source"], camera=row["camera"],
                    view=row["view"])

        # time conditions: embedded once
        features = embed(model, frames, model_args, device)
        for how in ["normal"] + TIME:
            if how in conditions and (row["clip"], how) not in done:
                prob = float(window_probs(model, features, model_args, device, how).mean())
                writer.writerow(dict(base, condition=how, prob=prob, area=0))

        # pixel conditions: greyed frames, embedded again
        if set(conditions) & set(PIXEL):
            keypoints = crop_keypoints(row, frame_indices, model_args.size)
        else:
            keypoints = None
        if keypoints is not None:
            for condition in PIXEL:
                if condition not in conditions or (row["clip"], condition) in done:
                    continue
                greyed, area = masked(frames, keypoints, condition)
                prob = window_probs(model, embed(model, greyed, model_args, device), model_args, device).mean()
                writer.writerow(dict(base, condition=condition, prob=float(prob), area=round(area, 4)))
        results_file.flush()

        if (count + 1) % 20 == 0:
            print(f"{count + 1}/{len(rows)} clips", flush=True)
    results_file.close()
    if not args.shard:
        summarize(results_path)


def tests_merge(args: argparse.Namespace):
    """Merges the main tests CSV and all its shard files into the main tests CSV (one row per clip x condition)."""
    main_path = OUT / f"tests_{args.split}.csv"
    shards = sorted(OUT.glob(f"tests_{args.split}.shard*of*.csv"))
    if main_path.exists():
        paths = [main_path] + shards
    else:
        paths = shards

    rows = {}
    for path in paths:
        with open(path) as file:
            for result in csv.DictReader(file):
                rows.setdefault((result["clip"], result["condition"]), result)

    temporary = main_path.with_suffix(".tmp")
    with open(temporary, "w", newline="") as file:
        writer = csv.DictWriter(file, TESTS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows.values())
    temporary.replace(main_path)
    print(f"{len(shards)} shard files + main -> {main_path}: {len(rows)} rows, {len({key[0] for key in rows})} clips")


def summarize(results_path: Path):
    """Prints the clip AUC (all, clinical, induced), the mean change of P(lame) and the area per condition."""
    with open(results_path) as file:
        results = list(csv.DictReader(file))
    by_clip = {}
    for result in results:
        by_clip.setdefault(result["clip"], {})[result["condition"]] = result

    print(f"\n{results_path.name}: clip AUC and mean change of P(lame) vs normal (lame clips / control clips)")
    print(f"  {'condition':12s} {'n':>4s} {'AUC':>6s} {'clin':>6s} {'induc':>6s} {'dP lame':>8s} {'dP ctrl':>8s} {'area':>5s}")
    for condition in ["normal"] + TIME + PIXEL:
        clips = [clip for clip, conditions in by_clip.items() if condition in conditions and "normal" in conditions]
        if not clips:
            continue
        labels = np.array([int(by_clip[clip][condition]["label"]) for clip in clips])
        probs = np.array([float(by_clip[clip][condition]["prob"]) for clip in clips])
        changes = np.array([float(by_clip[clip][condition]["prob"]) - float(by_clip[clip]["normal"]["prob"])
                            for clip in clips])
        sources = np.array([by_clip[clip][condition]["source"] for clip in clips])
        area = np.mean([float(by_clip[clip][condition]["area"]) for clip in clips])
        clinical = sources == "clinical"
        induced = sources == "induced"
        print(f"  {condition:12s} {len(clips):4d} {auc(labels, probs):6.3f} {auc(labels[clinical], probs[clinical]):6.3f} "
              f"{auc(labels[induced], probs[induced]):6.3f} {changes[labels == 1].mean():+8.3f} "
              f"{changes[labels == 0].mean():+8.3f} {area:5.0%}")


def attribution(model, frames: np.ndarray, model_args: Namespace, device: str) -> tuple[np.ndarray, list]:
    """Signed patch maps (gradient x activation into the last block) and the window probabilities.

    Args:
        model: the fine-tuned model
        frames (np.ndarray): [n, S, S, 3] RGB crops
        model_args (Namespace): the run's arguments (window, size)
        device (str): torch device

    Returns:
        tuple[np.ndarray, list]: maps [n, g, g] (g = size / 16), averaged over the windows a frame is in, and
            (start, length, probability) per window
    """
    num_frames = len(frames)
    window = model_args.window
    grid = model_args.size // 16
    maps = torch.zeros(num_frames, grid * grid, device=device)
    counts = torch.zeros(num_frames, device=device)
    probs = []

    for window_start in windows(num_frames, window):
        inputs = LF.to_input(torch.from_numpy(frames[window_start:window_start + window]), device)
        length = len(inputs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.backbone(pixel_values=inputs, output_hidden_states=True)
            hidden = output.hidden_states[-2]
            hidden.retain_grad()
            last = output.last_hidden_state
            # frame feature: CLS token and mean patch token, as the model does
            features = torch.cat([last[:, 0], last[:, 1 + model.nreg:].mean(1)], 1).float()
            window_inputs = torch.zeros(1, window, features.shape[1], device=device)
            window_mask = torch.zeros(1, window, dtype=torch.bool, device=device)
            window_inputs[0, :length] = features
            window_mask[0, :length] = True
            logit = model.head(window_inputs, window_mask)
        logit.sum().backward()

        tokens = hidden.float()[:, 1 + model.nreg:]
        # relative to the frame's average patch: plain gradient x activation has a large offset shared by all patches
        cam = (hidden.grad.float()[:, 1 + model.nreg:] * (tokens - tokens.mean(1, keepdim=True))).sum(-1)
        maps[window_start:window_start + length] += cam.detach()
        counts[window_start:window_start + length] += 1
        probs.append((window_start, length, torch.sigmoid(logit).item()))
        model.zero_grad(set_to_none=True)

    maps = (maps / counts.clamp(min=1)[:, None]).view(num_frames, grid, grid).cpu().numpy()
    return maps, probs


def render(row: dict, maps: np.ndarray, probs: list, keypoints: np.ndarray | None, model_args: Namespace,
           out: Path) -> float:
    """Writes the heat-map video of a clip: crop with skeleton | heat map, and a strip with the window
    probabilities and the per-frame attribution.

    Args:
        row (dict): metadata row of the clip
        maps (np.ndarray): [n, g, g] maps from attribution()
        probs (list): (start, length, probability) per window
        keypoints (np.ndarray | None): [n, 18, 3] keypoints in crop pixels for the skeleton
        model_args (Namespace): the run's arguments (size, stride)
        out (Path): output mp4

    Returns:
        float: the clip probability (mean over the windows)
    """
    path = CROPS / row["split"] / row["label"] / f"{row['clip']}.mp4"
    capture = cv2.VideoCapture(str(path))
    size = model_args.size
    strip_height = 170
    # colour scale per frame; the strip shows how much each frame matters
    limits = np.percentile(np.abs(maps).reshape(len(maps), -1), 99, axis=1) + 1e-9
    importance = np.abs(maps).sum((1, 2))
    importance = importance / (importance.max() + 1e-9)
    num_video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    clip_prob = float(np.mean([prob for _, _, prob in probs]))
    raw = out.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 25, (2 * size, size + strip_height))

    def strip_x(frame: int) -> int:
        """x position of a video frame on the strip."""
        return int(10 + frame / max(num_video_frames - 1, 1) * (2 * size - 20))

    def strip_y(prob: float) -> int:
        """y position of a probability on the strip."""
        return int(10 + (1 - prob) * 90)

    # strip: window probabilities (horizontal segments over the frames they span) and frame attribution bars
    strip = np.full((strip_height, 2 * size, 3), 30, np.uint8)
    cv2.line(strip, (10, strip_y(0.5)), (2 * size - 10, strip_y(0.5)), (90, 90, 90), 1)
    for index, value in enumerate(importance):
        bar_x = strip_x(index * model_args.stride)
        bar_width = max(1, strip_x(model_args.stride) - strip_x(0) - 1)
        cv2.rectangle(strip, (bar_x, strip_height - 10 - int(value * 45)), (bar_x + bar_width, strip_height - 10),
                      (0, 170, 255), -1)
    for window_start, length, prob in probs:
        if prob > 0.5:
            color = (60, 60, 230)
        else:
            color = (230, 160, 60)
        cv2.line(strip, (strip_x(window_start * model_args.stride), strip_y(prob)),
                 (strip_x((window_start + length - 1) * model_args.stride), strip_y(prob)), color, 3)
    cv2.putText(strip, "window P(lame)  (0.5 line)", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    cv2.putText(strip, "frame attribution", (12, strip_height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 170, 255), 1)
    title = (f"{row['clip']}  true: {row['label']}  {row['source']} {row['camera']} {row['view']}   "
             f"clip P(lame) = {clip_prob:.2f}")

    for frame_index in range(num_video_frames):
        ok, image = capture.read()
        if not ok:
            break
        # the map of the nearest embedded frame
        map_index = min(len(maps) - 1, int(round(frame_index / model_args.stride)))
        heat_map = cv2.resize(maps[map_index], (size, size), interpolation=cv2.INTER_CUBIC) / limits[map_index]
        heat_map = np.clip(heat_map, -1, 1)
        heat = np.zeros((size, size, 3), np.float32)
        heat[..., 2] = np.clip(heat_map, 0, 1)  # red: towards lame (BGR)
        heat[..., 0] = np.clip(-heat_map, 0, 1)  # blue: towards healthy
        alpha = np.abs(heat_map)[..., None] * 0.75
        overlay = (image.astype(np.float32) * (1 - alpha) + heat * 255 * alpha).astype(np.uint8)

        left = image.copy()
        if keypoints is not None:
            frame_keypoints = keypoints[map_index]
            for start, end in EDGES:
                if frame_keypoints[start, 2] > 0.3 and frame_keypoints[end, 2] > 0.3:
                    cv2.line(left, tuple(frame_keypoints[start, :2].astype(int)), tuple(frame_keypoints[end, :2].astype(int)),
                             (255, 255, 255), 1, cv2.LINE_AA)

        frame_strip = strip.copy()
        cv2.line(frame_strip, (strip_x(frame_index), 0), (strip_x(frame_index), strip_height), (255, 255, 255), 1)
        frame = np.vstack([np.hstack([left, overlay]), frame_strip])
        cv2.rectangle(frame, (0, 0), (2 * size, 28), (0, 0, 0), -1)
        cv2.putText(frame, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "red = towards lame, blue = towards healthy", (size + 8, size - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(frame)
    writer.release()

    # re-encoded to H.264 so it plays everywhere
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-crf", "20",
                    "-pix_fmt", "yuv420p", str(out)], check=True)
    raw.unlink()
    return clip_prob


def pick_clips() -> list[str]:
    """Side-view test clips: the most confident lame (clinical, induced), the most confident control, the worst
    false positive and the worst false negative."""
    with open(CROPS / "metadata.csv") as file:
        meta = {row["clip"]: row for row in csv.DictReader(file)}
    with open(RUN / "test_clips.csv") as file:
        predictions = [dict(prediction, prob=float(prediction["prob"]), label=int(prediction["label"]))
                       for prediction in csv.DictReader(file)
                       if meta[prediction["clip"]]["view"] == "side" and int(prediction["windows"]) >= 3]

    def by_prob(prediction: dict) -> float:
        return prediction["prob"]

    picked = [
        max((x for x in predictions if x["label"] == 1 and x["source"] == "clinical"), key=by_prob),
        max((x for x in predictions if x["label"] == 1 and x["source"] == "induced"), key=by_prob),
        min((x for x in predictions if x["label"] == 0), key=by_prob),
        max((x for x in predictions if x["label"] == 0), key=by_prob),
        min((x for x in predictions if x["label"] == 1), key=by_prob),
    ]
    return [prediction["clip"] for prediction in picked]


def video(args: argparse.Namespace):
    """Computes the attribution maps of the chosen clips and renders their heat-map videos."""
    device = "cuda"
    model, model_args = load_model(device)
    with open(CROPS / "metadata.csv") as file:
        meta = {row["clip"]: row for row in csv.DictReader(file)}
    clips = args.clips or pick_clips()
    (OUT / "video").mkdir(parents=True, exist_ok=True)

    for clip in clips:
        row = meta[clip]
        num_frames = LF.clip_lengths([row], CROPS)[clip]
        frame_indices = np.arange(0, num_frames, model_args.stride)
        frames = LF.read_frames(CROPS / row["split"] / row["label"] / f"{clip}.mp4", frame_indices, model_args.size)
        maps, probs = attribution(model, frames, model_args, device)
        np.savez_compressed(OUT / "video" / f"{clip}_maps.npz", maps=maps, idx=frame_indices,
                            probs=np.array(probs, dtype=float))
        if args.maps_only:
            print(f"{clip}: maps -> {OUT / 'video' / (clip + '_maps.npz')}", flush=True)
            continue

        keypoints = crop_keypoints(row, frame_indices, model_args.size)
        prob = render(row, maps, probs, keypoints, model_args, OUT / "video" / f"{clip}.mp4")
        print(f"{clip} ({row['label']}, {row['source']}): P(lame) {prob:.2f} -> {OUT / 'video' / (clip + '.mp4')}", flush=True)


REGIONS = ["hooves", "front_legs", "hind_legs", "head", "tail", "back", "body", "background"]


def region_fractions(keypoints: np.ndarray, size: int, grid: int) -> np.ndarray:
    """Fraction of each patch covered by each disjoint region (REGIONS order = precedence).

    Args:
        keypoints (np.ndarray): [18, 3] keypoints of one frame in crop pixels
        size (int): crop size
        grid (int): patches per side

    Returns:
        np.ndarray: [len(REGIONS), grid, grid]
    """
    taken = np.zeros((size, size), bool)
    out = []
    for name in REGIONS:
        if name in PARTS:
            mask = part_mask(keypoints, PARTS[name], size)
        elif name == "body":
            mask = cow_mask(keypoints, size)
        else:
            mask = np.ones((size, size), bool)
        mask &= ~taken
        taken |= mask
        out.append(cv2.resize(mask.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA))
    return np.stack(out)


# SuperAnimal-Quadruped (zero-shot, 39 points, pose_superanimal_dataset.py): finer regions over the whole cow.
# index: 0 nose 1 upper_jaw 2 lower_jaw 3/4 mouth_end_r/l 5 r_eye 6/7 r_earbase/end 10 l_eye 11/12 l_earbase/end
# 15 neck_base 16 neck_end 17 throat_base 18 throat_end 19 back_base 20 back_end 21 back_middle 22 tail_base
# 23 tail_end 24/25/26 front_left thai/knee/paw 27/28/29 front_right thai/knee/paw 30 back_left_paw
# 31/32 back_left/right_thai 33/34 back_left/right_knee 35 back_right_paw 36 belly_bottom 37/38 body_middle_r/l
# Only points with confidence >= SA_CONF are drawn (its tail end and throat often sit on the background).
# Each region: (discs at points, lines along edges, filled hull of points or None, disc radius, line half-width
# [, longest edge drawn]), all as fractions of the crop side. Leg edges longer than 0.3 are dropped: in front/back
# views SuperAnimal sometimes joins a hip on one side to a knee on the other. Listed in precedence order: a pixel
# goes to the first region that covers it.
SA_CONF = 0.3
SA_PARTS = {
    "hooves": ([26, 29, 30, 35], [], None, 0.035, 0),
    "front_lower_legs": ([], [(25, 26), (28, 29)], None, 0, 0.025, 0.3),
    "hind_lower_legs": ([], [(33, 30), (34, 35)], None, 0, 0.025, 0.3),
    "eyes": ([5, 10], [], None, 0.02, 0),
    "ears": ([6, 7, 11, 12], [(6, 7), (11, 12)], None, 0.02, 0.02),
    "muzzle": ([0, 1, 2, 3, 4], [], [0, 1, 2, 3, 4], 0.03, 0),
    "front_upper_legs": ([], [(24, 25), (27, 28)], None, 0, 0.035, 0.3),
    "hind_upper_legs": ([], [(31, 33), (32, 34)], None, 0, 0.04, 0.3),
    "tail": ([22], [(22, 23)], None, 0.03, 0.02),
    "face": ([], [], [0, 1, 2, 5, 10, 6, 11], 0, 0),
    "neck": ([15, 16, 17, 18], [(16, 19), (15, 17)], [15, 16, 17, 18], 0.04, 0.04),
    "back": ([], [(19, 21), (21, 20), (20, 22)], None, 0, 0.04),
    "belly": ([36], [], None, 0.06, 0),
}
SA_TORSO = [16, 15, 17, 19, 21, 20, 22, 36, 24, 27, 31, 32, 25, 28, 33, 34]
SA_REGIONS = list(SA_PARTS) + ["body", "background"]
# keypoint set: (keypoint folder, regions, output file suffix)
KPSETS = {"dlc18": (KP, REGIONS, ""), "sa39": (ROOT / "pose_keypoints_sa39", SA_REGIONS, "_sa39")}


def sa_part_mask(keypoints: np.ndarray, spec: tuple, size: int) -> np.ndarray:
    """Mask of one SuperAnimal region (spec as in SA_PARTS), drawn from its sure keypoints only."""
    points, edges, hull, disc_radius, line_half_width = spec[:5]
    if len(spec) > 5:
        max_length = spec[5] * size
    else:
        max_length = np.inf

    mask = np.zeros((size, size), np.uint8)
    sure = keypoints[:, 2] >= SA_CONF  # NaN -> False
    pixels = np.nan_to_num(keypoints[:, :2]).round().astype(np.int32)
    for point in points:
        if sure[point]:
            cv2.circle(mask, tuple(pixels[point]), max(1, int(disc_radius * size)), 1, -1)
    for start, end in edges:
        if sure[start] and sure[end] and np.hypot(*(pixels[start] - pixels[end])) <= max_length:
            cv2.line(mask, tuple(pixels[start]), tuple(pixels[end]), 1, max(1, int(2 * line_half_width * size)))
    if hull is not None:
        hull_points = [point for point in hull if sure[point]]
        if len(hull_points) >= 3:
            cv2.fillConvexPoly(mask, cv2.convexHull(pixels[hull_points]), 1)
    return mask.astype(bool)


def sa_cow_mask(keypoints: np.ndarray, size: int) -> np.ndarray:
    """Mask of the whole cow from SuperAnimal's points: all regions plus the filled torso hull."""
    mask = np.zeros((size, size), bool)
    for spec in SA_PARTS.values():
        mask |= sa_part_mask(keypoints, spec, size)
    return mask | sa_part_mask(keypoints, (SA_TORSO, [], SA_TORSO, 0.06, 0), size)


def sa_region_fractions(keypoints: np.ndarray, size: int, grid: int) -> np.ndarray:
    """[len(SA_REGIONS), grid, grid] like region_fractions, from SuperAnimal's 39 points."""
    taken = np.zeros((size, size), bool)
    out = []
    for name in SA_REGIONS:
        if name in SA_PARTS:
            mask = sa_part_mask(keypoints, SA_PARTS[name], size)
        elif name == "body":
            mask = sa_cow_mask(keypoints, size)
        else:
            mask = np.ones((size, size), bool)
        mask &= ~taken
        taken |= mask
        out.append(cv2.resize(mask.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def run_args() -> Namespace:
    """The run's training arguments (size, stride, window) without loading the model."""
    metrics_path = RUN / "metrics.json"
    if metrics_path.exists():
        return Namespace(**json.loads(metrics_path.read_text())["args"])
    return Namespace(**torch.load(RUN / "best.pt", map_location="cpu", weights_only=False)["args"])


def regions(args: argparse.Namespace):
    """Attribution share per body region on every clip of a split; resumable.

    The attribution maps are cached per clip in OUT/maps_<split>/<clip>.npz, so another keypoint set or region
    definition (--kp) only needs the CPU.
    """
    device = "cuda"
    kp_dir, region_names, suffix = KPSETS[args.kp]
    if args.kp == "dlc18":
        fractions_function = region_fractions
    else:
        fractions_function = sa_region_fractions
    # the model is only loaded when a clip's maps are not cached
    model = None
    model_args = run_args()
    cache = OUT / f"maps_{args.split}"
    cache.mkdir(parents=True, exist_ok=True)

    with open(CROPS / "metadata.csv") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == args.split]
    if args.limit:
        rows = rows[::max(1, len(rows) // args.limit)][:args.limit]
    if args.reverse:
        rows = rows[::-1]
    lengths = LF.clip_lengths(rows, CROPS)
    OUT.mkdir(parents=True, exist_ok=True)

    results_path = OUT / f"regions_{args.split}{suffix}.csv"
    done = set()
    new = not results_path.exists()
    if not new:
        with open(results_path) as file:
            done = {result["clip"] for result in csv.DictReader(file)}
    results_file = open(results_path, "a", newline="")
    writer = csv.DictWriter(results_file, ["clip", "label", "source", "camera", "view", "prob", "region", "area",
                                           "abs_share", "pos_share", "neg_share"])
    if new:
        writer.writeheader()

    grid = model_args.size // 16
    skipped = 0
    for count, row in enumerate(rows):
        if row["clip"] in done:
            continue
        frame_indices = np.arange(0, lengths[row["clip"]], model_args.stride)
        keypoints = crop_keypoints(row, frame_indices, model_args.size, kp_dir)
        if keypoints is None:
            skipped += 1
            continue

        cache_path = cache / f"{row['clip']}.npz"
        if cache_path.exists():
            cached = np.load(cache_path)
            maps = cached["maps"].astype(np.float32)
            prob = float(cached["prob"])
        else:
            if model is None:
                model, model_args = load_model(device)
            frames = LF.read_frames(CROPS / row["split"] / row["label"] / f"{row['clip']}.mp4", frame_indices,
                                    model_args.size)
            maps, probs = attribution(model, frames, model_args, device)
            prob = float(np.mean([window_prob for _, _, window_prob in probs]))
            np.savez_compressed(cache / f"{row['clip']}.tmp.npz", maps=maps.astype(np.float16), prob=prob)
            (cache / f"{row['clip']}.tmp.npz").rename(cache_path)

        # [n, regions, g, g]
        fractions = np.stack([fractions_function(keypoints[index], model_args.size, grid) for index in range(len(maps))])
        absolute = np.abs(maps)
        positive = np.clip(maps, 0, None)
        negative = np.clip(-maps, 0, None)
        total = absolute.sum()
        base = dict(clip=row["clip"], label=int(row["label"] == "lame"), source=row["source"], camera=row["camera"],
                    view=row["view"], prob=round(prob, 5))
        for region_index, name in enumerate(region_names):
            region_fraction = fractions[:, region_index]
            writer.writerow(dict(base, region=name, area=round(float(region_fraction.mean()), 5),
                                 abs_share=round(float((absolute * region_fraction).sum() / total), 5),
                                 pos_share=round(float((positive * region_fraction).sum() / total), 5),
                                 neg_share=round(float((negative * region_fraction).sum() / total), 5)))
        results_file.flush()

        if (count + 1) % 20 == 0:
            print(f"{count + 1}/{len(rows)} clips", flush=True)
    results_file.close()

    if skipped:
        print(f"{skipped} clips skipped: no keypoints in {kp_dir}", flush=True)
    text = regions_summary(results_path)
    (OUT / f"regions_summary_{args.split}{suffix}.txt").write_text(text)
    print(text)


def regions_summary(results_path: Path) -> str:
    """Mean area, attribution share and enrichment per region, for all clips and per source x label and view."""
    with open(results_path) as file:
        results = list(csv.DictReader(file))
    region_names = list(dict.fromkeys(result["region"] for result in results))
    lines = [f"{results_path.parent.name}/{results_path.name}: mean over clips of the share of |attribution| per region "
             f"(enrichment = share / area; lame = share towards lame, healthy = towards healthy)"]

    # group name: (column, value) conditions a row must meet
    groups_of_rows = {"all": []}
    for source in ("clinical", "induced"):
        for label, label_name in ((1, "lame"), (0, "control")):
            groups_of_rows[f"{source} {label_name}"] = [("source", source), ("label", label)]
    for view in ("side", "front_back"):
        groups_of_rows[view] = [("view", view)]

    for group_name, conditions in groups_of_rows.items():
        selected = []
        for result in results:
            matches = True
            for column, value in conditions:
                if column == "label":
                    matches = matches and int(result["label"]) == value
                else:
                    matches = matches and result[column] == value
            if matches:
                selected.append(result)
        num_clips = len({result["clip"] for result in selected})
        if not num_clips:
            continue

        lines.append(f"\n  {group_name} ({num_clips} clips)")
        lines.append(f"    {'region':16s} {'area':>6s} {'share':>6s} {'enrich':>6s} {'lame':>6s} {'healthy':>7s}")
        for region in region_names:
            region_results = [result for result in selected if result["region"] == region]
            means = {column: np.mean([float(result[column]) for result in region_results])
                     for column in ("area", "abs_share", "pos_share", "neg_share")}
            enrichment = means["abs_share"] / max(means["area"], 1e-9)
            lines.append(f"    {region:16s} {means['area']:6.1%} {means['abs_share']:6.1%} {enrichment:6.2f} "
                         f"{means['pos_share']:6.1%} {means['neg_share']:7.1%}")
    return "\n".join(lines)


def direction(row: dict) -> str:
    """Walking direction of a clip from its boxes and DLC keypoints.

    side: "to_right" or "to_left" (box centre drift if it moves > 10 % of the picture width, otherwise which way
    the nose points vs the tail). front_back: "toward" (box grows and the nose is seen, mean confidence > 0.5),
    "away" (box shrinks, no nose), otherwise "unclear".
    """
    folder = DS / row["split"] / row["label"]
    with open(folder / f"{row['clip']}.csv") as file:
        boxes = np.array([[float(box[column]) for column in ("x1", "y1", "x2", "y2")] for box in csv.DictReader(file)])
    keypoints = np.load(KP / row["split"] / row["label"] / f"{row['clip']}.npy")
    frames = np.arange(len(boxes))

    if row["view"] == "side":
        # drift of the box centre over the clip, as a fraction of the picture width
        movement = np.polyfit(frames, (boxes[:, 0] + boxes[:, 2]) / 2, 1)[0] * len(boxes) / float(row["width"])
        sure = (keypoints[:, 0, 2] > .3) & (keypoints[:, 7, 2] > .3)
        if sure.any():
            facing = np.median(keypoints[sure, 0, 0] - keypoints[sure, 7, 0])
        else:
            facing = movement
        if abs(movement) > .1:
            sign = movement
        else:
            sign = facing
        if sign > 0:
            return "to_right"
        return "to_left"

    heights = boxes[:, 3] - boxes[:, 1]
    grows = np.polyfit(frames, heights, 1)[0] > 0
    nose_seen = keypoints[:, 0, 2].mean() > .5
    if grows and nose_seen:
        return "toward"
    if not grows and not nose_seen:
        return "away"
    return "unclear"


GROUP_CONDS = ["normal", "freeze", "background", "cow", "front_legs", "hind_legs", "hooves", "head", "back"]


def groups(results_path: Path, boot: int = 1000):
    """Prints the clip AUC per condition, split by source x camera x view and by walking direction; the normal
    AUC with a 90 % bootstrap interval over cows.

    Args:
        results_path (Path): tests CSV
        boot (int): bootstrap draws per group
    """
    with open(DS / "metadata.csv") as file:
        meta = {row["clip"]: row for row in csv.DictReader(file)}
    by_clip = {}
    with open(results_path) as file:
        for result in csv.DictReader(file):
            by_clip.setdefault(result["clip"], {})[result["condition"]] = float(result["prob"])
    clips = sorted(by_clip)
    for clip in clips:
        meta[clip]["direction"] = direction(meta[clip])
    # one generator for all tables
    rng = np.random.default_rng(0)

    def table(title: str, keys: tuple):
        print(f"\n{title}: clip AUC (n lame/control clips, cows; normal with 90 % cow-bootstrap interval)")
        print(f"  {'group':34s} {'n':>9s} {'cows':>4s} {'normal':>17s}"
              + "".join(f" {condition[:9]:>9s}" for condition in GROUP_CONDS[1:]))
        cells = {}
        for clip in clips:
            cells.setdefault(tuple(meta[clip][key] for key in keys), []).append(clip)

        for group in sorted(cells):
            group_clips = cells[group]
            labels = np.array([int(meta[clip]["label"] == "lame") for clip in group_clips])
            cow_ids = np.array([meta[clip]["cow_id"] for clip in group_clips])
            line = f"  {' '.join(group):34s} {f'{labels.sum()}/{(1 - labels).sum()}':>9s} {len(set(cow_ids)):4d}"
            if labels.all() or not labels.any():
                print(line + "  only one class")
                continue

            probs = np.array([by_clip[clip]["normal"] for clip in group_clips])
            unique_cows = np.unique(cow_ids)
            boot_aucs = []
            for _ in range(boot):
                selected = np.concatenate([np.flatnonzero(cow_ids == cow) for cow in rng.choice(unique_cows, len(unique_cows))])
                if 0 < labels[selected].sum() < len(selected):
                    boot_aucs.append(auc(labels[selected], probs[selected]))
            lo, hi = np.percentile(boot_aucs, [5, 95])
            line += f" {auc(labels, probs):.3f} [{lo:.2f}-{hi:.2f}]"
            for condition in GROUP_CONDS[1:]:
                line += f" {auc(labels, [by_clip[clip][condition] for clip in group_clips]):9.3f}"
            print(line)

    table("source x camera x view", ("source", "camera", "view"))
    table("source x view x walking direction", ("source", "view", "direction"))
    table("source x camera x view x walking direction", ("source", "camera", "view", "direction"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run", help="fine-tune run dir (best.pt); default runs/lameness_ft/dinov3_ft4_720, "
                                      "others write to runs/lameness_explain/<run name>/")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    tests_parser = subparsers.add_parser("tests")
    tests_parser.add_argument("--split", default="test")
    tests_parser.add_argument("--limit", type=int, default=0, help="only N clips (spread over the list)")
    tests_parser.add_argument("--eval-batch", type=int, default=16, help="frames per backbone call (16: ~3 GB, fits beside YOLO)")
    tests_parser.add_argument("--conds", default="", help="comma list, e.g. normal,freeze (quick motion check); default all. "
                                                          "Resumable: a later full run only adds the missing conditions")
    tests_parser.add_argument("--shard", default="", help="K/N: only every N-th clip from K, written to tests_<split>.shardKofN.csv "
                                                          "(several GPUs/jobs at once); then tests-merge")
    tests_parser.add_argument("--reverse", action="store_true", help="clips from the end of the list (with --shard: own file "
                                                                     "tests_<split>.shardKofNr.csv, so it can run beside the forward shard)")
    tests_parser.set_defaults(f=tests)

    merge_parser = subparsers.add_parser("tests-merge", help="merge the shard files of tests --shard into tests_<split>.csv")
    merge_parser.add_argument("--split", default="test")
    merge_parser.set_defaults(f=tests_merge)

    summary_parser = subparsers.add_parser("summary")
    summary_parser.add_argument("--split", default="test")
    summary_parser.set_defaults(f=lambda parsed: summarize(OUT / f"tests_{parsed.split}.csv"))

    groups_parser = subparsers.add_parser("groups")
    groups_parser.add_argument("--split", default="test")
    groups_parser.set_defaults(f=lambda parsed: groups(OUT / f"tests_{parsed.split}.csv"))

    video_parser = subparsers.add_parser("video")
    video_parser.add_argument("clips", nargs="*")
    video_parser.add_argument("--maps-only", action="store_true", help="only save OUT/video/<clip>_maps.npz (maps [n, g, g] of "
                              "crop frames idx, window probs as (start, length, p)), no mp4")
    video_parser.set_defaults(f=video)

    regions_parser = subparsers.add_parser("regions")
    regions_parser.add_argument("--split", default="test")
    regions_parser.add_argument("--limit", type=int, default=0, help="only N clips (spread over the list)")
    regions_parser.add_argument("--reverse", action="store_true", help="last clip first: a second GPU can fill the map cache from "
                                "the other end (merge the caches, then rerun without it)")
    regions_parser.add_argument("--kp", choices=list(KPSETS), default="dlc18", help="dlc18: our fine-tuned 18 points (regions_"
                                "<split>.csv); sa39: zero-shot SuperAnimal 39 points, finer regions (regions_<split>_sa39.csv)")
    regions_parser.set_defaults(f=regions)

    regions_summary_parser = subparsers.add_parser("regions-summary")
    regions_summary_parser.add_argument("--split", default="test")
    regions_summary_parser.add_argument("--kp", choices=list(KPSETS), default="dlc18")
    regions_summary_parser.set_defaults(
        f=lambda parsed: print(regions_summary(OUT / f"regions_{parsed.split}{KPSETS[parsed.kp][2]}.csv")))
    args = parser.parse_args()

    # another run: its outputs go to a folder of its own
    if args.run and Path(args.run).resolve() != RUN:
        RUN = Path(args.run).resolve()
        OUT = OUT / RUN.name
    args.f(args)
