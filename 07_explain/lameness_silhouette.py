"""
Silhouette test for the DINOv3 lameness classifier: SAM 3 cow masks, the cow filled with one flat colour.

    ../.venv/bin/python lameness_silhouette.py masks [--split test] [--limit N]
    ../.venv-rfdetr/bin/python lameness_silhouette.py [--run DIR] eval [--split test]

masks (../.venv, Ultralytics SAM 3): for every embedded frame of a clip (every STRIDE-th frame of the 720 px crop
    video from lameness_crops.py, as the classifier sees it) SAM 3 segments the cow with the dataset box (mapped
    into the crop) as a box exemplar and the text prompt "cow". Of the detections the mask whose box overlaps the
    prompt box most is kept (no detection: empty mask, flagged).
    -> ../runs/lameness_silhouette/masks/<split>/<clip>.npz (packed bool masks [n, S, S], score, iou); resumable.
eval (../.venv-rfdetr): the classifier (lameness_explain.load_model, --run as there) on the clips with masks:
    sam_cow          cow pixels filled with one static colour (ImageNet mean grey): only the silhouette's outline
                     and its movement are left, no texture, coat or leg detail
    sam_background   everything except the cow filled: the cow alone
    -> ../runs/lameness_silhouette/<run>/tests_<split>.csv (same columns as lameness_explain), then a summary
    with the unmasked "normal" probability from lameness_explain's tests CSV of the same run.
"""

import argparse
import csv
import time
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CROPS = ROOT / "lameness_crops" / "s720"
DS = ROOT / "cow_lameness_dataset"
OUT = ROOT / "runs" / "lameness_silhouette"
STRIDE, SIZE = 4, 720  # as the classifier (lameness_finetune defaults of the runs)
GREY = np.array([0.485, 0.456, 0.406]) * 255
CONDS = ["sam_cow", "sam_background"]


def crop_boxes(row: dict, frame_indices: np.ndarray, size: int) -> np.ndarray:
    """Dataset boxes of some frames in crop pixels (the crop of lameness_crops.crop).

    Args:
        row (dict): metadata row of the clip
        frame_indices (np.ndarray): frames of the clip
        size (int): crop size in pixels

    Returns:
        np.ndarray: [frames, 4] boxes xyxy, clipped to the crop
    """
    with open(DS / row["split"] / row["label"] / f"{row['clip']}.csv") as file:
        boxes = list(csv.DictReader(file))

    out = []
    for index in frame_indices:
        box = boxes[min(index, len(boxes) - 1)]
        x1, y1, x2, y2 = (float(box[column]) for column in ("x1", "y1", "x2", "y2"))
        # the square crop around the box centre, side = the longer box side
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        longer_side = max(x2 - x1, y2 - y1)
        crop_x = int(round(center_x - longer_side / 2))
        crop_y = int(round(center_y - longer_side / 2))
        side = max(int(round(longer_side)), 1)
        scale = size / side
        out.append([(x1 - crop_x) * scale, (y1 - crop_y) * scale, (x2 - crop_x) * scale, (y2 - crop_y) * scale])
    return np.clip(np.array(out), 0, size - 1)


def read_every(path: Path, stride: int) -> list[np.ndarray]:
    """Reads every stride-th frame of a video (BGR)."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    index = 0
    while True:
        ok = capture.grab()
        if not ok:
            break
        if index % stride == 0:
            frames.append(capture.retrieve()[1])
        index += 1
    return frames


def iou(box_a, box_b) -> float:
    """IoU of two boxes [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return intersection / (area_a + area_b - intersection + 1e-9)


def masks_cmd(args: argparse.Namespace):
    """Segments the cow in the embedded frames of every clip of a split with SAM 3 and saves the masks."""
    from ultralytics.models.sam import SAM3SemanticPredictor

    predictor = SAM3SemanticPredictor(overrides=dict(conf=0.25, imgsz=1008, task="segment", mode="predict",
                                                     model=str(ROOT / "sam3.pt"), half=True, save=False, verbose=False))
    with open(CROPS / "metadata.csv") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == args.split]
    # --limit: N clips spread over the list
    if args.limit:
        rows = rows[::max(1, len(rows) // args.limit)][:args.limit]

    mask_dir = OUT / "masks" / args.split
    mask_dir.mkdir(parents=True, exist_ok=True)
    todo = [row for row in rows if not (mask_dir / f"{row['clip']}.npz").exists()]
    print(f"{len(todo)} of {len(rows)} clips to do", flush=True)

    start = time.time()
    num_frames = 0
    for count, row in enumerate(todo):
        frames = read_every(CROPS / row["split"] / row["label"] / f"{row['clip']}.mp4", STRIDE)
        boxes = crop_boxes(row, np.arange(len(frames)) * STRIDE, SIZE)
        masks = np.zeros((len(frames), SIZE, SIZE), bool)
        scores = np.zeros(len(frames), np.float32)
        overlaps = np.zeros(len(frames), np.float32)

        for position, (frame, box) in enumerate(zip(frames, boxes)):
            predictor.set_image(frame)
            result = predictor(bboxes=[box.tolist()], text=["cow"])[0]
            if result.masks is None or not len(result.boxes):
                continue
            # the detection that overlaps the prompt box most
            detected_boxes = result.boxes.xyxy.float().cpu().numpy().astype(np.float64)
            best = max(range(len(detected_boxes)), key=lambda index: iou(box, detected_boxes[index]))
            masks[position] = result.masks.data[best].cpu().numpy().astype(bool)
            scores[position] = float(result.boxes.conf[best])
            overlaps[position] = iou(box, detected_boxes[best])

        # written to a temporary name first, so an interrupted clip is redone
        np.savez_compressed(mask_dir / f"{row['clip']}.tmp.npz", masks=np.packbits(masks, axis=-1), n=len(frames),
                            score=scores, iou=overlaps)
        (mask_dir / f"{row['clip']}.tmp.npz").rename(mask_dir / f"{row['clip']}.npz")

        num_frames += len(frames)
        if (count + 1) % 10 == 0 or count + 1 == len(todo):
            elapsed = time.time() - start
            eta_hours = (len(todo) - count - 1) * elapsed / (count + 1) / 3600
            print(f"{count + 1}/{len(todo)} clips, {num_frames / elapsed:.1f} frames/s, "
                  f"empty {np.mean(scores == 0):.1%} (last clip), ETA {eta_hours:.1f} h", flush=True)


def load_masks(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads the masks [n, SIZE, SIZE], SAM scores and IoUs of a clip."""
    saved = np.load(path)
    return np.unpackbits(saved["masks"], axis=-1, count=SIZE).astype(bool), saved["score"], saved["iou"]


def eval_cmd(args: argparse.Namespace):
    """Runs the classifier on the clips with masks, with the cow or the background filled; resumable."""
    import lameness_explain as E
    import lameness_finetune as LF

    device = "cuda"
    model, model_args = E.load_model(device)
    model_args.eval_batch = args.eval_batch
    assert model_args.stride == STRIDE and model_args.size == SIZE, "masks were made for stride 4 / 720 px"

    with open(CROPS / "metadata.csv") as file:
        rows = {row["clip"]: row for row in csv.DictReader(file) if row["split"] == args.split}
    mask_dir = OUT / "masks" / args.split
    out = OUT / E.RUN.name
    out.mkdir(parents=True, exist_ok=True)

    # clips and conditions already in the results file are skipped
    results_path = out / f"tests_{args.split}.csv"
    done = set()
    new = not results_path.exists()
    if not new:
        with open(results_path) as file:
            done = {(result["clip"], result["condition"]) for result in csv.DictReader(file)}

    results_file = open(results_path, "a", newline="")
    writer = csv.DictWriter(results_file, ["clip", "label", "source", "camera", "view", "condition", "prob", "area", "empty"])
    if new:
        writer.writeheader()

    mask_files = [path for path in sorted(mask_dir.glob("*.npz")) if not path.name.endswith(".tmp.npz")]
    for count, mask_file in enumerate(mask_files):
        clip = mask_file.stem
        if all((clip, condition) in done for condition in CONDS):
            continue

        row = rows[clip]
        masks, scores, _ = load_masks(mask_file)
        lengths = LF.clip_lengths([row], CROPS)
        frame_indices = np.arange(0, lengths[clip], STRIDE)
        frames = LF.read_frames(CROPS / row["split"] / row["label"] / f"{clip}.mp4", frame_indices, SIZE)
        num_frames = min(len(frames), len(masks))
        frames = frames[:num_frames]
        masks = masks[:num_frames]
        base = dict(clip=clip, label=int(row["label"] == "lame"), source=row["source"], camera=row["camera"],
                    view=row["view"], empty=round(float(np.mean(scores[:num_frames] == 0)), 4))

        for condition in CONDS:
            if (clip, condition) in done:
                continue
            if condition == "sam_cow":
                filled = masks
            else:
                filled = ~masks
            masked_frames = frames.copy()
            masked_frames[filled] = GREY.astype(np.uint8)
            prob = E.window_probs(model, E.embed(model, masked_frames, model_args, device), model_args, device).mean()
            writer.writerow(dict(base, condition=condition, prob=float(prob), area=round(float(filled.mean()), 4)))
        results_file.flush()

        if (count + 1) % 20 == 0:
            print(f"{count + 1}/{len(mask_files)} clips", flush=True)
    results_file.close()
    summarize(results_path, E)


def summarize(results_path: Path, E):
    """Prints the clip AUC (all / clinical / induced), the mean change of P(lame) and the masked area per condition.

    The keypoint-mask conditions and the unmasked "normal" come from the lameness_explain tests of the same run.

    Args:
        results_path (Path): tests CSV written by eval_cmd
        E: the lameness_explain module (its OUT already set by --run)
    """
    by_clip = {}
    with open(E.OUT / "tests_test.csv") as file:
        for result in csv.DictReader(file):
            if result["condition"] in ("normal", "cow", "background"):
                by_clip.setdefault(result["clip"], {})[result["condition"]] = result
    with open(results_path) as file:
        for result in csv.DictReader(file):
            by_clip.setdefault(result["clip"], {})[result["condition"]] = result
    clips = [clip for clip, conditions in by_clip.items() if all(name in conditions for name in ["normal"] + CONDS)]

    print(f"\n{results_path}: {len(clips)} clips; clip AUC (all / clinical / induced), mean dP(lame) lame / control, area")
    names = {"cow": "cow (keypoint mask)", "background": "background (keypoint mask)"}
    for condition in ["normal", "cow", "sam_cow", "background", "sam_background"]:
        condition_clips = [clip for clip in clips if condition in by_clip[clip]]
        labels = np.array([int(by_clip[clip][condition]["label"]) for clip in condition_clips])
        probs = np.array([float(by_clip[clip][condition]["prob"]) for clip in condition_clips])
        probs_normal = np.array([float(by_clip[clip]["normal"]["prob"]) for clip in condition_clips])
        sources = np.array([by_clip[clip][condition]["source"] for clip in condition_clips])
        area = np.mean([float(by_clip[clip][condition]["area"]) for clip in condition_clips])
        clinical = sources == "clinical"
        induced = sources == "induced"
        change = probs - probs_normal
        print(f"  {names.get(condition, condition):27s} {E.auc(labels, probs):.3f} / "
              f"{E.auc(labels[clinical], probs[clinical]):.3f} / {E.auc(labels[induced], probs[induced]):.3f}   "
              f"{np.mean(change[labels == 1]):+.3f} / {np.mean(change[labels == 0]):+.3f}   {area:.0%}")

    empty = np.mean([float(by_clip[clip]["sam_cow"]["empty"]) for clip in clips])
    print(f"  frames without a SAM mask: {empty:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run", help="as lameness_explain --run (eval only)")
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    masks_parser = subparsers.add_parser("masks")
    masks_parser.add_argument("--split", default="test")
    masks_parser.add_argument("--limit", type=int, default=0)
    masks_parser.set_defaults(f=masks_cmd)
    eval_parser = subparsers.add_parser("eval")
    eval_parser.add_argument("--split", default="test")
    eval_parser.add_argument("--eval-batch", type=int, default=16)
    eval_parser.set_defaults(f=eval_cmd)
    args = parser.parse_args()

    # --run: the explain module's run and output folder
    if args.cmd == "eval" and args.run:
        import lameness_explain as E

        if Path(args.run).resolve() != E.RUN:
            E.RUN = Path(args.run).resolve()
            E.OUT = E.OUT / E.RUN.name
    args.f(args)
