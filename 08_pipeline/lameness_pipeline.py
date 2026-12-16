"""
End-to-end DINO lameness pipeline on a video, with timing.

    cd "Cow Detection"
    ../.venv-rfdetr/bin/python lameness_pipeline.py predict VIDEO... [--run DIR]
    ../.venv-rfdetr/bin/python lameness_pipeline.py test [--limit N] [--detect-every 1]   # the dataset's test clips

video -> RF-DETR Large (large_v1, fine-tuned) cow box -> box grown 5 % in width and height around the centre (as
build_dataset.py) -> square crop, side max(w, h), resized to 720 px (lameness_crops.crop) -> fine-tuned DINOv3 +
temporal head (best.pt of a lameness_finetune run) -> P(lame) of the clip: the mean over windows of 16 used frames
with a half-window step, exactly as lameness_finetune.evaluate.

The classifier only uses every stride-th frame (4, from the run's arguments), so by default only those frames go
through the detector and the crop (--detect-every 1: the detector runs on every frame, as a live system tracking the
cow would). Main cow: the most confident box (>= --conf) on the first frame, then the box with the highest IoU with
the previous one (the most confident if none overlaps by >= 0.1); a frame without a box keeps the previous box.

Differences to the evaluation in the report: detector boxes instead of the reviewed ground-truth boxes, and crops
straight from the decoded frame (the training crops went through H.264 at crf 17 once more).

Output of test: ../runs/pipeline/<run>[_det1]/pipeline_test.csv (pipeline vs ground-truth-box probability, box IoU)
and timing.json (seconds and frames/s per stage, end to end, peak GPU memory).
"""

import argparse
import csv
import json
import sys
import time
import cv2
import numpy as np
import torch
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import lameness_finetune as LF  # noqa: E402
from lameness_crops import crop  # noqa: E402

DS = ROOT / "cow_lameness_dataset"
DET_WEIGHTS = ROOT / "runs" / "rfdetr" / "large_v1" / "checkpoint_best_total.pth"
RUN = ROOT / "runs" / "lameness_ft" / "dinov3_ft4_720_center_delta_advframe_video01"
DET_SIZE = 1024  # detector input: long side, like the detector's training images
GROWTH = 0.05


class Timer:
    """Adds up the seconds spent in each stage."""

    def __init__(self):
        self.t = {}

    def add(self, stage: str, seconds: float):
        self.t[stage] = self.t.get(stage, 0.0) + seconds


def sync():
    """Waits for the GPU, so the timing of a stage includes its GPU work."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one box [x1, y1, x2, y2] with each of the boxes [k, 4]."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return intersection / (box_area + boxes_area - intersection)


class Pipeline:
    """Detector + DINO classifier on whole videos.

    Args:
        run: lameness_finetune run folder with best.pt
        det_weights: RF-DETR Large weights
        detect_every (int): run the detector on every N-th frame (0 = the classifier's stride)
        conf (float): detector threshold for candidate boxes
        det_batch (int): frames per detector call
        eval_batch (int): frames per DINOv3 call
        smooth (int): moving average of the detector boxes over this many detector frames (1 = none)
    """

    def __init__(self, run, det_weights, detect_every=0, conf=0.3, det_batch=16, eval_batch=64, smooth=1):
        import rfdetr

        checkpoint = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=False)
        self.args = Namespace(**checkpoint["args"])
        self.args.eval_batch = eval_batch
        self.model = LF.Model(self.args).to("cuda").eval()
        self.model.load_state_dict(checkpoint["state"], strict=False)

        self.det = rfdetr.RFDETRLarge(pretrain_weights=str(det_weights))
        try:
            self.det.optimize_for_inference()
        except Exception as error:  # noqa: BLE001
            print("optimize_for_inference failed, running unoptimised:", error, file=sys.stderr)

        self.detect_every = detect_every or self.args.stride
        self.conf = conf
        self.det_batch = det_batch
        self.smooth = smooth
        self.timer = Timer()

    def detect(self, frames: list[np.ndarray]) -> list[tuple]:
        """Runs the detector on full-resolution BGR frames.

        Args:
            frames (list[np.ndarray]): BGR frames

        Returns:
            list[tuple]: per frame (boxes [k, 4] xyxy in frame pixels, confidences [k])
        """
        start = time.perf_counter()
        small_frames = []
        scales = []
        for frame in frames:
            height, width = frame.shape[:2]
            scale = min(DET_SIZE / max(width, height), 1.0)
            if scale < 1:
                frame = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
            # the detector wants RGB
            small_frames.append(np.ascontiguousarray(frame[:, :, ::-1]))
            scales.append(scale)
        self.timer.add("detect_prep", time.perf_counter() - start)

        start = time.perf_counter()
        detections = []
        for first in range(0, len(small_frames), self.det_batch):
            result = self.det.predict(small_frames[first:first + self.det_batch], threshold=self.conf)
            if isinstance(result, list):
                detections += result
            else:
                detections += [result]
        sync()
        self.timer.add("detect", time.perf_counter() - start)

        # back to the frame's own pixels
        return [(np.asarray(detection.xyxy, float) / scale, np.asarray(detection.confidence, float))
                for detection, scale in zip(detections, scales)]

    @staticmethod
    def track(detections: list[tuple], shape: tuple) -> list[np.ndarray]:
        """Picks the main cow's box on every detector frame (see the top of the file).

        Args:
            detections (list[tuple]): (boxes, confidences) per frame, from detect()
            shape (tuple): frame shape, for the whole-frame box when no frame has a detection

        Returns:
            list[np.ndarray]: one box per frame; frames before the first detection get the first box
        """
        boxes = []
        previous = None
        for frame_boxes, confidences in detections:
            if len(confidences):
                if previous is None:
                    box = frame_boxes[np.argmax(confidences)]
                else:
                    overlaps = iou(previous, frame_boxes)
                    if overlaps.max() >= 0.1:
                        box = frame_boxes[np.argmax(overlaps)]
                    else:
                        box = frame_boxes[np.argmax(confidences)]
                previous = box
            boxes.append(previous)

        whole_frame = np.array([0, 0, shape[1], shape[0]], float)
        first = next((box for box in boxes if box is not None), whole_frame)
        return [first if box is None else box for box in boxes]

    @torch.no_grad()
    def __call__(self, video, gt_boxes: dict = None) -> dict:
        """Classifies one video.

        Args:
            video: path of the video
            gt_boxes (dict): {frame: grown xyxy}; given, the detector is skipped (check of the rest of the pipeline
                against the evaluation on ground-truth boxes)

        Returns:
            dict: prob, windows, frames, used (classifier frames), detected (detector frames),
                boxes {frame: grown xyxy}
        """
        args = self.args
        timer = self.timer

        # decode, keeping only the frames the detector or the classifier needs
        start = time.perf_counter()
        capture = cv2.VideoCapture(str(video))
        frames = {}
        num_frames = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if num_frames % self.detect_every == 0 or num_frames % args.stride == 0:
                frames[num_frames] = frame
            num_frames += 1
        capture.release()
        timer.add("decode", time.perf_counter() - start)

        if gt_boxes is not None:
            detector_frames = []
        else:
            detector_frames = sorted(index for index in frames if index % self.detect_every == 0)
        # the frames the classifier sees (as EvalClips)
        used_frames = list(range(0, num_frames, args.stride))
        shape = frames[0].shape

        if gt_boxes is None:
            detections = self.detect([frames[index] for index in detector_frames])
            tracked = dict(zip(detector_frames, self.track(detections, shape)))
            # centred moving average of the detector boxes (less frame-to-frame jitter)
            if self.smooth > 1:
                tracked_frames = sorted(tracked)
                tracked_boxes = np.array([tracked[index] for index in tracked_frames])
                half = self.smooth // 2
                tracked = {index: tracked_boxes[max(0, position - half):position + half + 1].mean(0)
                           for position, index in enumerate(tracked_frames)}

        # crops of the used frames
        start = time.perf_counter()
        boxes = {}
        crops = np.zeros((len(used_frames), args.size, args.size, 3), np.uint8)
        for position, index in enumerate(used_frames):
            if gt_boxes is not None:
                box = tuple(gt_boxes[index])
            else:
                # the box of the last detector frame at or before this frame, grown like the dataset boxes
                x1, y1, x2, y2 = tracked[max(frame for frame in detector_frames if frame <= index)]
                grow_x = (x2 - x1) * GROWTH / 2
                grow_y = (y2 - y1) * GROWTH / 2
                box = (max(x1 - grow_x, 0), max(y1 - grow_y, 0), min(x2 + grow_x, shape[1]), min(y2 + grow_y, shape[0]))
            boxes[index] = box
            crops[position] = crop(frames[index], box, args.size)[:, :, ::-1]
        timer.add("crop", time.perf_counter() - start)

        # DINOv3 features of every used frame, then the head on windows with a half-window step
        start = time.perf_counter()
        crops_tensor = torch.from_numpy(crops)
        features = []
        for first in range(0, len(crops_tensor), args.eval_batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                batch = LF.to_input(crops_tensor[first:first + args.eval_batch], "cuda")
                features.append(self.model.frames(batch).float())
        features = torch.cat(features)

        window = args.window
        window_starts = list(range(0, max(1, len(features) - window + 1), max(1, window // 2)))
        windows = torch.zeros(len(window_starts), window, features.shape[1], device="cuda")
        mask = torch.zeros(len(window_starts), window, dtype=torch.bool, device="cuda")
        for position, window_start in enumerate(window_starts):
            segment = features[window_start:window_start + window]
            windows[position, :len(segment)] = segment
            mask[position, :len(segment)] = True
        prob = torch.sigmoid(self.model.head(windows, mask)).mean().item()
        sync()
        timer.add("dino", time.perf_counter() - start)

        return dict(prob=prob, windows=len(window_starts), frames=num_frames, used=len(used_frames),
                    detected=len(detector_frames), boxes=boxes)


def gtb(row: dict) -> dict:
    """Ground-truth boxes of a dataset clip (already grown 5 %): {frame: [x1, y1, x2, y2]}."""
    with open(DS / row["split"] / row["label"] / f"{row['clip']}.csv") as file:
        return {int(box["frame"]): [float(box[column]) for column in ("x1", "y1", "x2", "y2")]
                for box in csv.DictReader(file)}


def test(args: argparse.Namespace):
    """Runs the pipeline on the dataset's test clips and writes the predictions and the timing.

    Args:
        args (argparse.Namespace): the command line arguments, see the bottom of the file
    """
    from sklearn.metrics import roc_auc_score

    run = Path(args.run)
    with open(DS / "metadata.csv") as file:
        meta = [row for row in csv.DictReader(file) if row["split"] == "test"]
    # --limit: N clips spread over the list
    if args.limit:
        meta = meta[::max(1, len(meta) // args.limit)][:args.limit]

    # the run's own test predictions on the ground-truth boxes, for comparison
    reference_path = next(path for path in (run / "test_clips_metacentrum.csv", run / "test_clips.csv") if path.exists())
    with open(reference_path) as file:
        reference = {row["clip"]: float(row["prob"]) for row in csv.DictReader(file)}

    out_name = run.name
    if args.detect_every:
        out_name += f"_det{args.detect_every}"
    if args.smooth > 1:
        out_name += f"_smooth{args.smooth}"
    if args.gt_boxes:
        out_name += "_gtboxes"
    out = ROOT / "runs" / "pipeline" / out_name
    out.mkdir(parents=True, exist_ok=True)

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    pipeline = Pipeline(run, args.det_weights, args.detect_every, args.conf, args.det_batch, args.eval_batch, args.smooth)
    sync()
    load_seconds = time.perf_counter() - start

    # warm-up (cudnn autotuning, first allocations): not timed
    for row in meta[:args.warmup]:
        if args.gt_boxes:
            warmup_boxes = gtb(row)
        else:
            warmup_boxes = None
        pipeline(DS / "test" / row["label"] / f"{row['clip']}.mp4", warmup_boxes)
    pipeline.timer = Timer()

    rows = []
    num_frames = 0
    num_used = 0
    num_detected = 0
    video_seconds = 0.0
    latencies = []
    start_all = time.perf_counter()
    for count, row in enumerate(meta, 1):
        video = DS / "test" / row["label"] / f"{row['clip']}.mp4"
        gt = gtb(row)

        start = time.perf_counter()
        if args.gt_boxes:
            result = pipeline(video, gt)
        else:
            result = pipeline(video, None)
        latencies.append(time.perf_counter() - start)

        # how well the pipeline's boxes match the ground truth
        ious = [iou(np.array(box), np.array([gt[frame]]))[0] for frame, box in result["boxes"].items() if frame in gt]
        rows.append(dict(clip=row["clip"], cow_id=row["cow_id"], source=row["source"], camera=row["camera"],
                         view=row["view"], label=int(row["label"] == "lame"), prob_pipeline=round(result["prob"], 5),
                         prob_gt_boxes=round(reference.get(row["clip"], float("nan")), 5),
                         mean_iou=round(float(np.mean(ious)), 4), min_iou=round(float(np.min(ious)), 4),
                         frames=result["frames"], seconds=round(latencies[-1], 3)))

        num_frames += result["frames"]
        num_used += result["used"]
        num_detected += result["detected"]
        video_seconds += result["frames"] / float(row["fps"] or 25)
        if count % 50 == 0:
            print(f"{count}/{len(meta)} clips, {num_frames / (time.perf_counter() - start_all):.0f} video frames/s", flush=True)
    total_seconds = time.perf_counter() - start_all

    with open(out / "pipeline_test.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    labels = np.array([row["label"] for row in rows])
    probs_pipeline = np.array([row["prob_pipeline"] for row in rows])
    probs_gt = np.array([row["prob_gt_boxes"] for row in rows])
    stages = pipeline.timer.t
    if num_detected:
        detector_fps = round(num_detected / (stages["detect"] + stages["detect_prep"]), 1)
    else:
        detector_fps = None

    timing = dict(
        clips=len(rows), video_frames=num_frames, video_seconds=round(video_seconds, 1), classifier_frames=num_used,
        detector_frames=num_detected, load_seconds=round(load_seconds, 1), total_seconds=round(total_seconds, 1),
        video_frames_per_s=round(num_frames / total_seconds, 1), realtime_factor=round(video_seconds / total_seconds, 2),
        clip_latency_s=dict(median=round(float(np.median(latencies)), 3),
                            p90=round(float(np.percentile(latencies, 90)), 3),
                            max=round(float(np.max(latencies)), 3)),
        stage_seconds={stage: round(seconds, 1) for stage, seconds in stages.items()},
        stage_frames_per_s=dict(decode=round(num_frames / stages["decode"], 1), detector=detector_fps,
                                crop=round(num_used / stages["crop"], 1), dino=round(num_used / stages["dino"], 1)),
        peak_gpu_mem_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
        gpu=torch.cuda.get_device_name(), detect_every=pipeline.detect_every, stride=pipeline.args.stride, run=run.name,
        auc_pipeline=round(roc_auc_score(labels, probs_pipeline), 4), auc_gt_boxes=round(roc_auc_score(labels, probs_gt), 4),
        prob_abs_diff=dict(mean=round(float(np.mean(np.abs(probs_pipeline - probs_gt))), 4),
                           max=round(float(np.max(np.abs(probs_pipeline - probs_gt))), 4)),
        same_decision=round(float(np.mean((probs_pipeline >= 0.5) == (probs_gt >= 0.5))), 4),
        box_iou=dict(mean=round(float(np.mean([row["mean_iou"] for row in rows])), 4),
                     clips_min_below_05=int(sum(row["min_iou"] < 0.5 for row in rows))),
    )
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run", default=str(RUN), help="lameness_finetune run dir with best.pt")
    parser.add_argument("--det-weights", default=str(DET_WEIGHTS))
    parser.add_argument("--detect-every", type=int, default=0, help="detector on every N-th frame (0 = the classifier's stride)")
    parser.add_argument("--conf", type=float, default=0.3, help="detector threshold for candidate boxes")
    parser.add_argument("--det-batch", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=64, help="frames per DINOv3 call")
    parser.add_argument("--smooth", type=int, default=1, help="moving average of the detector boxes over N detector frames")
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("videos", nargs="+")
    test_parser = subparsers.add_parser("test")
    test_parser.add_argument("--limit", type=int, default=0, help="only N test clips, spread over the list")
    test_parser.add_argument("--warmup", type=int, default=3, help="clips run before timing starts")
    test_parser.add_argument("--gt-boxes", action="store_true", help="ground-truth boxes instead of the detector (pipeline check)")
    args = parser.parse_args()

    if args.cmd == "predict":
        pipeline = Pipeline(args.run, args.det_weights, args.detect_every, args.conf, args.det_batch, args.eval_batch,
                            args.smooth)
        for video in args.videos:
            result = pipeline(video)
            if result["prob"] >= 0.5:
                decision = "lame"
            else:
                decision = "healthy"
            print(f"{video}: P(lame) {result['prob']:.3f} ({decision}), {result['frames']} frames, "
                  f"{result['windows']} windows")
    else:
        test(args)
