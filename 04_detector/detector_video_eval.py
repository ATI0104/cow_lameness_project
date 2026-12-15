"""
Runs a cow detector on EVERY frame of the dataset's test clips and scores it against the reviewed boxes.

    ../.venv-rfdetr/bin/python detector_video_eval.py predict rfdetr ../runs/rfdetr/large_v1/checkpoint_best_total.pth --name rfdetr_large_v1
    ../.venv/bin/python        detector_video_eval.py predict yolo   ../runs/yolo/x_v1/weights/best.pt --name yolo_x_v1
    ../.venv-rfdetr/bin/python detector_video_eval.py predict rfdetr-coco coco --name rfdetr_large_coco
    ../.venv/bin/python        detector_video_eval.py predict yolo-coco ../yolo26x.pt --name yolo26x_coco
    python detector_video_eval.py merge NAME
    python detector_video_eval.py score NAME [NAME ...]

The detector test set (detector_data.py) only has every 20th frame; this checks the same cows on all frames (227k),
including the frames left out of the training data (multi-cow, several boxes, interpolated).
rfdetr-coco / yolo-coco = the pretrained COCO models (RF-DETR Large checkpoint, class 21; YOLO26x, class 19), cow
detections only. Clips and ground truth: ../cow_lameness_dataset + ../final_dataset.

predict: frames scaled like the training images (long side 1024), the top 10 detections per frame (score >= 0.001)
    go to ../runs/video_eval/NAME/dets.csv.gz. Resumable per clip; --shard splits the clips over several GPUs
    (joined with merge).
score: (1) COCO mAP (pycocotools, maxDets 10) on all "clean" frames (the kind used for training: no multi-cow, one
    box, not interpolated) and per source / camera / view; (2) for every frame incl. the hard ones: recall of the
    main cow at IoU 0.5 / 0.75 with the detections >= 0.5, extra boxes per frame (false positives, or other cows on
    multi-cow frames), and mean IoU of the best detection.
Ground truth: tight boxes from final_dataset/clips.pkl (no 5 % growth), as in detector_data.py.
load_detector is also used by detector_image_eval.py and detector_photo_eval.py.
"""

import argparse
import contextlib
import csv
import gzip
import io
import json
import pickle
import sys
import time
import numpy as np
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "cow_lameness_dataset"
FD = ROOT / "final_dataset"
OUT = ROOT / "runs" / "video_eval"
SIZE = 1024


def test_clips() -> tuple[dict, list, dict]:
    """The test clips with their boxes.

    Returns:
        tuple: ({clip: metadata row}, clips of clips.pkl sorted by name, {video: set of multi-cow frames})
    """
    with open(DS / "metadata.csv") as file:
        meta = {row["clip"]: row for row in csv.DictReader(file) if row["split"] == "test"}
    clips = [clip for clip in pickle.loads((FD / "clips.pkl").read_bytes()) if clip["clip"] in meta]
    multi_cow = defaultdict(set)
    with open(FD / "multi_cow_frames.csv") as file:
        for row in csv.DictReader(file):
            multi_cow[row["video"]].add(int(row["frame"]))
    return meta, sorted(clips, key=lambda clip: clip["clip"]), multi_cow


def load_detector(kind: str, weights: str, device: str):
    """Loads a detector and returns a function: list of RGB uint8 frames -> [(boxes xyxy, scores)] per frame.

    Args:
        kind (str): rfdetr, yolo (fine-tuned), rfdetr-coco or yolo-coco (pretrained, cow class only)
        weights (str): weights file (ignored for rfdetr-coco)
        device (str): device of the YOLO models

    Returns:
        the detector function
    """
    if kind == "rfdetr-coco":
        import rfdetr

        model = rfdetr.RFDETRLarge()  # COCO weights

        def run(frames):
            out = model.predict(frames, threshold=0.001)
            if not isinstance(out, list):
                out = [out]
            # COCO class 21 = cow
            return [(detection.xyxy[detection.class_id == 21], detection.confidence[detection.class_id == 21])
                    for detection in out]
        return run

    if kind == "yolo-coco":
        from ultralytics import YOLO

        model = YOLO(weights)

        def run(frames):
            # same imgsz as the fine-tuned YOLO (704 = RF-DETR Large's resolution); COCO class 19 = cow
            results = model.predict([frame[:, :, ::-1] for frame in frames], imgsz=704, conf=0.001, classes=[19],
                                    max_det=10, half=True, device=device, verbose=False)
            return [(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()) for result in results]
        return run

    if kind == "rfdetr":
        import rfdetr

        model = rfdetr.RFDETRLarge(pretrain_weights=weights)
        try:
            model.optimize_for_inference()
        except Exception as error:  # noqa: BLE001
            print("optimize_for_inference failed, running unoptimised:", error, file=sys.stderr)

        def run(frames):
            out = model.predict(frames, threshold=0.001)
            if not isinstance(out, list):
                out = [out]
            return [(detection.xyxy, detection.confidence) for detection in out]
        return run

    from ultralytics import YOLO

    model = YOLO(weights)

    def run(frames):
        # YOLO wants BGR
        results = model.predict([frame[:, :, ::-1] for frame in frames], imgsz=704, conf=0.001, max_det=10, half=True,
                                device=device, verbose=False)
        return [(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()) for result in results]
    return run


def predict(args: argparse.Namespace):
    """Runs the detector on every frame of the test clips and appends the detections to dets.csv.gz."""
    import cv2

    meta, clips, _ = test_clips()
    out = OUT / args.name
    # clips done elsewhere (e.g. a local run moved to a cluster): left out before sharding
    if args.exclude:
        skip = set(Path(args.exclude).read_text().split())
        clips = [clip for clip in clips if clip["clip"] not in skip]
    # every N-th clip from K, to its own folder; joined with merge
    if args.shard:
        shard, num_shards = map(int, args.shard.split("/"))
        clips = clips[shard::num_shards]
        out = out / f"shard{shard}of{num_shards}"
    out.mkdir(parents=True, exist_ok=True)
    done_file = out / "done.txt"
    if done_file.exists():
        done = set(done_file.read_text().split())
    else:
        done = set()

    run = load_detector(args.kind, args.weights, args.device)
    detections_file = gzip.open(out / "dets.csv.gz", "at")
    start = time.time()
    num_frames = 0
    for count, clip in enumerate(clips, 1):
        if clip["clip"] in done:
            continue
        clip_meta = meta[clip["clip"]]
        capture = cv2.VideoCapture(str(DS / clip_meta["split"] / clip_meta["label"] / f"{clip['clip']}.mp4"))
        rows = []
        batch = []
        batch_frames = []

        def flush():
            """Detects on the batch and keeps the top 10 detections per frame."""
            for frame_index, (boxes, confidences) in zip(batch_frames, run(batch)):
                order = np.argsort(-confidences)[:10]
                for box, confidence in zip(boxes[order], confidences[order]):
                    rows.append(f"{clip['clip']},{frame_index},{box[0]:.1f},{box[1]:.1f},{box[2]:.1f},{box[3]:.1f},"
                                f"{confidence:.4f}\n")

        frame_index = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            height, width = image.shape[:2]
            scale = min(SIZE / max(width, height), 1.0)
            if scale < 1:
                image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
            batch.append(np.ascontiguousarray(image[:, :, ::-1]))
            batch_frames.append(frame_index)
            frame_index += 1
            if len(batch) == args.batch:
                flush()
                batch = []
                batch_frames = []
        if batch:
            flush()
        capture.release()

        if frame_index != len(clip["boxes"]):
            print(f"WARNING {clip['clip']}: {frame_index} frames decoded, {len(clip['boxes'])} boxes", file=sys.stderr)
        detections_file.write("".join(rows))
        detections_file.flush()
        with open(done_file, "a") as file:
            file.write(clip["clip"] + "\n")
        num_frames += frame_index
        if count % 20 == 0:
            elapsed = time.time() - start
            print(f"{count}/{len(clips)} clips, {num_frames / elapsed:.1f} fps", flush=True)
    detections_file.close()
    print("done")


def iou(boxes: np.ndarray, box: np.ndarray) -> np.ndarray:
    """IoU of each of the boxes [k, 4] with one box [4] (xyxy)."""
    overlap_x = np.maximum(0, np.minimum(boxes[:, 2], box[2]) - np.maximum(boxes[:, 0], box[0]))
    overlap_y = np.maximum(0, np.minimum(boxes[:, 3], box[3]) - np.maximum(boxes[:, 1], box[1]))
    intersection = overlap_x * overlap_y
    boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    return intersection / (boxes_area + box_area - intersection)


def merge(args: argparse.Namespace):
    """Joins NAME/shard*of*/ into NAME/dets.csv.gz and done.txt."""
    out = OUT / args.name
    shards = sorted(out.glob("shard*of*"))
    done = [clip for shard in shards for clip in (shard / "done.txt").read_text().split()]
    assert len(done) == len(set(done)), "a clip is in two shards"
    with gzip.open(out / "dets.csv.gz", "wb") as file:
        for shard in shards:
            file.write(gzip.decompress((shard / "dets.csv.gz").read_bytes()))
    (out / "done.txt").write_text("".join(clip + "\n" for clip in done))
    print(len(shards), "shards,", len(done), "clips ->", out)


def coco_map(frames: list[dict], detections: dict) -> dict:
    """COCO mAP of the detections on some frames (pycocotools).

    Args:
        frames (list[dict]): frames with their scaled ground-truth box ("gt")
        detections (dict): {(clip, frame): [(x1, y1, x2, y2, score)]}

    Returns:
        dict: n, mAP_50_95, mAP_50, mAP_75, mAR_10
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ground_truth = dict(images=[], annotations=[], categories=[{"id": 0, "name": "cow"}])
    predictions = []
    for index, frame in enumerate(frames):
        ground_truth["images"].append(dict(id=index))
        x1, y1, x2, y2 = frame["gt"]
        ground_truth["annotations"].append(dict(id=index, image_id=index, category_id=0, bbox=[x1, y1, x2 - x1, y2 - y1],
                                                area=(x2 - x1) * (y2 - y1), iscrowd=0))
        for x1, y1, x2, y2, score in detections.get((frame["clip"], frame["j"]), []):
            predictions.append(dict(image_id=index, category_id=0, bbox=[x1, y1, x2 - x1, y2 - y1], score=score))

    coco = COCO()
    coco.dataset = ground_truth
    coco.createIndex()
    if predictions:
        results = coco.loadRes(predictions)
    else:
        results = COCO()
    evaluation = COCOeval(coco, results, "bbox")
    # stats[0] is read at maxDets 100 (the detections are capped at 10 anyway)
    evaluation.params.maxDets = [1, 10, 100]
    with contextlib.redirect_stdout(io.StringIO()):
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    return dict(n=len(frames), mAP_50_95=round(float(evaluation.stats[0]), 4), mAP_50=round(float(evaluation.stats[1]), 4),
                mAP_75=round(float(evaluation.stats[2]), 4), mAR_10=round(float(evaluation.stats[8]), 4))


def per_frame(frames: list[dict], detections: dict) -> dict:
    """Recall of the main cow at IoU 0.5 / 0.75, mean best IoU and extra boxes per frame (detections >= 0.5)."""
    recall_50 = 0
    recall_75 = 0
    extra = 0
    ious = []
    for frame in frames:
        frame_detections = np.array(detections.get((frame["clip"], frame["j"]), []), float).reshape(-1, 5)
        frame_detections = frame_detections[frame_detections[:, 4] >= 0.5]
        if len(frame_detections):
            overlaps = iou(frame_detections[:, :4], frame["gt"])
            best = overlaps.max()
            # boxes off the cow, and more than one box on it
            extra += int(((overlaps < 0.5)).sum()) + max(0, int((overlaps >= 0.5).sum()) - 1)
        else:
            best = 0.0
        ious.append(best)
        recall_50 += best >= 0.5
        recall_75 += best >= 0.75

    num_frames = max(len(frames), 1)
    if ious:
        mean_best_iou = round(float(np.mean(ious)), 4)
    else:
        mean_best_iou = round(0, 4)
    return dict(n=len(frames), recall_50=round(recall_50 / num_frames, 4), recall_75=round(recall_75 / num_frames, 4),
                mean_best_iou=mean_best_iou, extra_boxes_per_frame=round(extra / num_frames, 4))


def score(args: argparse.Namespace):
    """Scores the detections of every NAME and writes NAME/metrics.json."""
    meta, clips, multi_cow = test_clips()
    for name in args.names:
        detections = defaultdict(list)
        with gzip.open(OUT / name / "dets.csv.gz", "rt") as file:
            for line in file:
                clip, frame_index, x1, y1, x2, y2, detection_score = line.split(",")
                detections[clip, int(frame_index)].append((float(x1), float(y1), float(x2), float(y2), float(detection_score)))

        # one entry per frame: groups, ground-truth box (scaled like the frames), kind
        frames = []
        for clip in clips:
            scale = min(SIZE / max(clip["width"], clip["height"]), 1.0)
            for frame_index, (frame, x1, y1, x2, y2, interpolated, num_boxes) in enumerate(clip["boxes"]):
                if frame in multi_cow[clip["video"]]:
                    kind = "multi_cow"
                elif num_boxes > 1:
                    kind = "several_boxes"
                elif interpolated:
                    kind = "interpolated"
                else:
                    kind = "clean"
                frames.append(dict(clip=clip["clip"], j=frame_index, gt=np.array([x1, y1, x2, y2]) * scale, kind=kind,
                                   source=clip["dataset"], camera=clip["camera"], view=clip["view"],
                                   label=meta[clip["clip"]]["label"]))
        missing = sum((frame["clip"], frame["j"]) not in detections for frame in frames)
        result = dict(name=name, frames=len(frames), frames_without_any_detection=missing, coco={}, per_frame={})

        clean = [frame for frame in frames if frame["kind"] == "clean"]
        result["coco"]["all_clean"] = coco_map(clean, detections)
        for key in ("source", "camera", "view", "label"):
            for value in sorted({frame[key] for frame in clean}):
                result["coco"][f"{key}={value}"] = coco_map([frame for frame in clean if frame[key] == value], detections)
        for kind in ("clean", "interpolated", "several_boxes", "multi_cow"):
            result["per_frame"][kind] = per_frame([frame for frame in frames if frame["kind"] == kind], detections)
        result["per_frame"]["all"] = per_frame(frames, detections)

        # worst clips by miss rate (recall 0.5), for looking at
        frames_of_clip = defaultdict(list)
        for frame in clean:
            frames_of_clip[frame["clip"]].append(frame)
        worst = sorted((per_frame(clip_frames, detections)["recall_50"], clip) for clip, clip_frames in frames_of_clip.items())[:15]
        result["worst_clips_recall_50"] = [dict(clip=clip, recall_50=recall) for recall, clip in worst]
        (OUT / name / "metrics.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    subparsers = parser.add_subparsers(dest="cmd", required=True)
    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("kind", choices=["rfdetr", "yolo", "rfdetr-coco", "yolo-coco"])
    predict_parser.add_argument("weights")
    predict_parser.add_argument("--name", required=True)
    predict_parser.add_argument("--batch", type=int, default=8)
    predict_parser.add_argument("--device", default="cuda")
    predict_parser.set_defaults(f=predict)
    predict_parser.add_argument("--exclude", help="file with clip names to skip (one per line)")
    predict_parser.add_argument("--shard", help="K/N: only every N-th clip from K, into NAME/shardKofN/ (several GPUs)")
    merge_parser = subparsers.add_parser("merge", help="join NAME/shard*of*/ into NAME/dets.csv.gz + done.txt")
    merge_parser.add_argument("name")
    merge_parser.set_defaults(f=merge)
    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("names", nargs="+")
    score_parser.set_defaults(f=score)
    args = parser.parse_args()
    args.f(args)
