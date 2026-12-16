"""
End-to-end pose lameness pipeline on a video, with timing, beside the DINO pipeline (lameness_pipeline.py).

    cd "Cow Detection"
    ../.venv-dlc/bin/python pose_pipeline.py test [--limit N] [--gt-boxes] [--detect-every N]
    ../.venv-dlc/bin/python pose_pipeline.py --classifier cnn test

video -> RF-DETR Large (large_v1) cow box on every frame -> box grown 5 % (as the dataset boxes the pose model was
trained and run on) -> fine-tuned DLC HRNet-w32 top-down pose, 18 points (../DLC_pose/fine_tuned, as
pose_keypoints_dlc) -> classifier -> P(lame) of the clip. Classifiers:
    lstm   Isaac's fixed preprocessing + 2-layer BiLSTM on 130-frame windows, stride 65 (../lstm/infer_clip.py,
           lstm_final.pt)
    cnn    the colleague's CNN + BiGRU (TrainC, all views, 3-seed ensemble, the CPU rerun)

Same detector settings and main-cow tracking as lameness_pipeline.py (detect, track and iou are copies, so the two
pipelines stay independent). Unlike DINO, the pose classifiers need every frame, so the detector runs on every
frame by default (--detect-every N keeps the box for N frames). The view (side or not) comes from the dataset
metadata: the LSTM's fixed preprocessing mirrors side views, and the pipeline has no view classifier of its own.

Runs in ../.venv-dlc (DeepLabCut needs numpy 1.26 / pandas 2.3); rfdetr is loaded from ../.venv-rfdetr's
site-packages, appended to sys.path so DLC's versions win (gives the same RF-DETR boxes as in .venv-rfdetr within
0.2 px).

Output: ../runs/pipeline/{lstm,cnn}[_detN][_gtboxes]/pipeline_test.csv (pipeline vs stored-track probability,
keypoint error vs the stored pose_keypoints_dlc tracks, box IoU) and timing.json (seconds and frames/s per stage,
end to end, peak GPU memory).
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# rfdetr; appended, so DLC's versions of the shared packages win
sys.path.append(str(ROOT / ".venv-rfdetr" / "lib" / "python3.12" / "site-packages"))
sys.path.insert(0, str(ROOT / "DLC_pose" / "scripts"))
sys.path.insert(0, str(ROOT / "lstm"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

DS = ROOT / "cow_lameness_dataset"
TRACKS = ROOT / "pose_keypoints_dlc"
DET_WEIGHTS = ROOT / "runs" / "rfdetr" / "large_v1" / "checkpoint_best_total.pth"
LSTM_WEIGHTS = ROOT / "lstm" / "lstm_final.pt"
CNN_DIR = ROOT / "runs" / "cnn"  # TrainC run, its export/ made by cnn_export.py
CNN_RUN = CNN_DIR / "TrainC_cpu"  # the CPU rerun
POSE_MODEL = ROOT / "DLC_pose" / "fine_tuned"
DET_SIZE = 1024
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
    """Detector + DLC pose + pose classifier on whole videos.

    Args:
        detect_every (int): run the detector on every N-th frame and keep the box in between
        conf (float): detector threshold for candidate boxes
        det_batch (int): frames per detector call
        pose_batch (int): frames per pose call
        classifier (str): "lstm" or "cnn"
    """

    def __init__(self, detect_every=1, conf=0.3, det_batch=16, pose_batch=64, classifier="lstm"):
        import rfdetr
        import predict as DP  # DLC_pose/scripts/predict.py

        self.DP = DP
        self.clf = classifier
        self.det = rfdetr.RFDETRLarge(pretrain_weights=str(DET_WEIGHTS))
        self.pose = DP.runner(POSE_MODEL, "cuda", pose_batch)

        if classifier == "lstm":
            import infer_clip as IC  # Isaac's LSTM (+ gait_lib preprocessing)

            self.IC = IC
            self.net, self.mu, self.sd, self.W = IC.load(LSTM_WEIGHTS, torch.device("cuda"))
        else:
            # the colleague's CNN (TrainC = all views): ensemble of its 3 seed models, as TrainC.main
            sys.path.insert(0, str(CNN_DIR / "code"))
            import TrainC as TC  # the run's copy (only paths and output changed); the import sets seeds and prints the device

            self.TC = TC
            # mean and std exported as .npz (the original pickles need numpy 2)
            norm = np.load(CNN_RUN / "export" / "norm.npz")
            self.cnn_mean = norm["mean"]
            self.cnn_std = norm["std"]
            self.cnn_models = []
            for state_file in sorted((CNN_RUN / "export").glob("state_seed*.pt")):
                model = TC.CNNBiGRUAttention().to(TC.DEVICE)
                model.load_state_dict(torch.load(state_file, map_location=TC.DEVICE))
                self.cnn_models.append(model.eval())
            assert len(self.cnn_models) == 3, len(self.cnn_models)

        self.detect_every = detect_every
        self.conf = conf
        self.det_batch = det_batch
        self.pose_batch = pose_batch
        self.timer = Timer()
        self.max_frames = 10 ** 9  # --max-frames (smoke tests only)

    def detect(self, frames: list[np.ndarray]) -> list[tuple]:
        """Runs the detector on full-resolution BGR frames (as lameness_pipeline.Pipeline.detect).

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
        """Picks the main cow's box on every detector frame (as lameness_pipeline.Pipeline.track).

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
    def __call__(self, video, view: str, gt_boxes: np.ndarray = None) -> dict:
        """Classifies one video.

        Args:
            video: path of the video
            view (str): the clip's view (the LSTM mirrors side views)
            gt_boxes (np.ndarray): [n, 4] already grown boxes; given, the detector is skipped

        Returns:
            dict: prob, frames, detected (detector frames), boxes [n, 4] grown xyxy, track [n, 18, 3]
        """
        timer = self.timer

        start = time.perf_counter()
        capture = cv2.VideoCapture(str(video))
        frames = []
        while len(frames) < self.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        capture.release()
        num_frames = len(frames)
        timer.add("decode", time.perf_counter() - start)

        shape = frames[0].shape
        detector_frames = []
        if gt_boxes is not None:
            boxes = np.asarray(gt_boxes[:num_frames], float)
        else:
            detector_frames = list(range(0, num_frames, self.detect_every))
            tracked = self.track(self.detect([frames[index] for index in detector_frames]), shape)
            # every frame gets the box of its detector frame, grown like the dataset boxes
            boxes = np.zeros((num_frames, 4))
            for index in range(num_frames):
                x1, y1, x2, y2 = tracked[index // self.detect_every]
                grow_x = (x2 - x1) * GROWTH / 2
                grow_y = (y2 - y1) * GROWTH / 2
                boxes[index] = (max(x1 - grow_x, 0), max(y1 - grow_y, 0), min(x2 + grow_x, shape[1]),
                                min(y2 + grow_y, shape[0]))

        # pose in chunks of the batch size, as pose_dlc_dataset.py
        start = time.perf_counter()
        track = []
        for first in range(0, num_frames, self.pose_batch):
            rgb_frames = [frame[:, :, ::-1] for frame in frames[first:first + self.pose_batch]]
            track.append(self.DP.predict(self.pose, rgb_frames, boxes[first:first + self.pose_batch].tolist()))
        track = np.concatenate(track)
        sync()
        timer.add("pose", time.perf_counter() - start)

        start = time.perf_counter()
        prob = self.classify(track, view)
        sync()
        timer.add(self.clf, time.perf_counter() - start)

        return dict(prob=prob, frames=num_frames, detected=len(detector_frames), boxes=boxes, track=track)

    @torch.no_grad()
    def classify(self, track: np.ndarray, view: str) -> float:
        """Probability of lame of a pose track (frames, 18, 3)."""
        if self.clf == "lstm":
            return self.IC.predict(self.net, self.mu, self.sd, self.W, track, view, torch.device("cuda"))

        # TrainC: features -> normalise (training mean and std) -> windows -> mean over the 3 seed models
        TC = self.TC
        clips = TC.normalise_clips([(TC.prepare_keypoints(track), 0)], self.cnn_mean, self.cnn_std)
        return float(np.mean([TC.predict_probs(model, clips)[0, 1] for model in self.cnn_models]))


def gt_boxes(row: dict) -> np.ndarray:
    """Ground-truth boxes of a dataset clip (already grown 5 %), [frames, 4] in frame order."""
    with open(DS / row["split"] / row["label"] / f"{row['clip']}.csv") as file:
        box_rows = list(csv.DictReader(file))
    box_rows = sorted(box_rows, key=lambda box: int(box["frame"]))
    return np.array([[float(box[column]) for column in ("x1", "y1", "x2", "y2")] for box in box_rows])


def kp_error(track: np.ndarray, reference: np.ndarray, reference_boxes: np.ndarray) -> float:
    """Keypoint error of a pose track against the stored track.

    The mean distance of the points the stored track is sure of (confidence >= 0.3), in units of sqrt(area) of
    the stored track's box (the pose model's own error measure); median over the frames.

    Args:
        track (np.ndarray): (frames, 18, 3) pipeline track
        reference (np.ndarray): (frames, 18, 3) stored track
        reference_boxes (np.ndarray): (frames, 4) boxes of the stored track

    Returns:
        float: the error; nan if no frame has a sure point
    """
    num_frames = min(len(track), len(reference), len(reference_boxes))
    distances = np.linalg.norm(track[:num_frames, :, :2] - reference[:num_frames, :, :2], axis=-1)
    sure = reference[:num_frames, :, 2] >= 0.3
    sizes = np.sqrt((reference_boxes[:num_frames, 2] - reference_boxes[:num_frames, 0])
                    * (reference_boxes[:num_frames, 3] - reference_boxes[:num_frames, 1]))

    per_frame = np.array([distances[frame][sure[frame]].mean() / sizes[frame]
                          for frame in range(num_frames) if sure[frame].any()])
    if len(per_frame):
        return float(np.median(per_frame))
    return float("nan")


def test(args: argparse.Namespace):
    """Runs the pipeline on the dataset's test clips and writes the predictions and the timing.

    Args:
        args (argparse.Namespace): the command line arguments, see the bottom of the file
    """
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score

    with open(DS / "metadata.csv") as file:
        meta = [row for row in csv.DictReader(file) if row["split"] == "test"]
    # --limit: N clips spread over the list
    if args.limit:
        meta = meta[::max(1, len(meta) // args.limit)][:args.limit]

    out_name = args.classifier
    if args.max_frames:
        out_name = "smoke_" + out_name
    if args.detect_every > 1:
        out_name += f"_det{args.detect_every}"
    if args.gt_boxes:
        out_name += "_gtboxes"
    out = ROOT / "runs" / "pipeline" / out_name
    out.mkdir(parents=True, exist_ok=True)

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    pipeline = Pipeline(args.detect_every, args.conf, args.det_batch, args.pose_batch, args.classifier)
    pipeline.max_frames = args.max_frames or 10 ** 9
    sync()
    load_seconds = time.perf_counter() - start

    # warm-up: not timed
    for row in meta[:args.warmup]:
        if args.gt_boxes:
            warmup_boxes = gt_boxes(row)
        else:
            warmup_boxes = None
        pipeline(DS / "test" / row["label"] / f"{row['clip']}.mp4", row["view"], warmup_boxes)
    pipeline.timer = Timer()

    rows = []
    latencies = []
    num_frames = 0
    num_detected = 0
    video_seconds = 0.0
    start_all = time.perf_counter()
    for count, row in enumerate(meta, 1):
        video = DS / "test" / row["label"] / f"{row['clip']}.mp4"
        boxes = gt_boxes(row)

        start = time.perf_counter()
        if args.gt_boxes:
            result = pipeline(video, row["view"], boxes)
        else:
            result = pipeline(video, row["view"], None)
        latencies.append(time.perf_counter() - start)

        # the stored track through the same classifier (not timed)
        reference = np.load(TRACKS / "test" / row["label"] / f"{row['clip']}.npy")
        prob_reference = pipeline.classify(reference, row["view"])

        num_compared = min(len(boxes), len(result["boxes"]))
        ious = [iou(boxes[frame], result["boxes"][frame][None])[0] for frame in range(num_compared)]
        rows.append(dict(clip=row["clip"], cow_id=row["cow_id"], source=row["source"], camera=row["camera"],
                         view=row["view"], label=int(row["label"] == "lame"), prob_pipeline=round(result["prob"], 5),
                         prob_stored_track=round(prob_reference, 5),
                         kp_error=round(kp_error(result["track"], reference, boxes), 4),
                         mean_iou=round(float(np.mean(ious)), 4), min_iou=round(float(np.min(ious)), 4),
                         frames=result["frames"], seconds=round(latencies[-1], 3)))

        num_frames += result["frames"]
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
    probs_stored = np.array([row["prob_stored_track"] for row in rows])
    stages = pipeline.timer.t
    if num_detected:
        detector_fps = round(num_detected / (stages["detect"] + stages["detect_prep"]), 1)
    else:
        detector_fps = None

    timing = dict(
        clips=len(rows), video_frames=num_frames, video_seconds=round(video_seconds, 1), detector_frames=num_detected,
        load_seconds=round(load_seconds, 1), total_seconds=round(total_seconds, 1),
        video_frames_per_s=round(num_frames / total_seconds, 1), realtime_factor=round(video_seconds / total_seconds, 2),
        clip_latency_s=dict(median=round(float(np.median(latencies)), 3),
                            p90=round(float(np.percentile(latencies, 90)), 3),
                            max=round(float(np.max(latencies)), 3)),
        stage_seconds={stage: round(seconds, 1) for stage, seconds in stages.items()},
        stage_frames_per_s={"decode": round(num_frames / stages["decode"], 1), "detector": detector_fps,
                            "pose": round(num_frames / stages["pose"], 1),
                            args.classifier: round(num_frames / stages[args.classifier], 1)},
        peak_gpu_mem_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
        gpu=torch.cuda.get_device_name(), detect_every=args.detect_every, gt_boxes=args.gt_boxes,
        classifier=args.classifier,
        auc_pipeline=round(roc_auc_score(labels, probs_pipeline), 4),
        auc_stored_tracks=round(roc_auc_score(labels, probs_stored), 4),
        balanced_acc_pipeline=round(balanced_accuracy_score(labels, probs_pipeline >= 0.5), 4),
        balanced_acc_stored_tracks=round(balanced_accuracy_score(labels, probs_stored >= 0.5), 4),
        prob_abs_diff=dict(mean=round(float(np.mean(np.abs(probs_pipeline - probs_stored))), 4),
                           max=round(float(np.max(np.abs(probs_pipeline - probs_stored))), 4)),
        same_decision=round(float(np.mean((probs_pipeline >= 0.5) == (probs_stored >= 0.5))), 4),
        kp_error_median=round(float(np.nanmedian([row["kp_error"] for row in rows])), 4),
        box_iou=dict(mean=round(float(np.mean([row["mean_iou"] for row in rows])), 4),
                     clips_min_below_05=int(sum(row["min_iou"] < 0.5 for row in rows))),
    )
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--detect-every", type=int, default=1, help="detector on every N-th frame, box kept in between")
    parser.add_argument("--classifier", choices=["lstm", "cnn"], default="lstm",
                        help="lstm = Isaac's BiLSTM (../lstm), cnn = the colleague's CNN, TrainC run (../runs/cnn/TrainC)")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--det-batch", type=int, default=16)
    parser.add_argument("--pose-batch", type=int, default=64, help="64 = as the stored pose_keypoints_dlc tracks")
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    test_parser = subparsers.add_parser("test", help="the dataset's test clips")
    test_parser.add_argument("--limit", type=int, default=0)
    test_parser.add_argument("--warmup", type=int, default=3)
    test_parser.add_argument("--max-frames", type=int, default=0, help="cut every clip to N frames (smoke test; output smoke_lstm*)")
    test_parser.add_argument("--gt-boxes", action="store_true", help="dataset boxes instead of the detector (pose/LSTM check)")
    args = parser.parse_args()
    test(args)
