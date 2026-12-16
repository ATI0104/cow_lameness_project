"""Fine-tuned DLC HRNet (../fine_tuned, best snapshot) on every frame of every clip of the lameness dataset
(--dataset: metadata.csv + {split}/{label}/<clip>.mp4 and <clip>.csv), top-down on the dataset boxes (<clip>.csv,
the same 5%-grown boxes the pose model was trained on).

Output --out/{train,val,test}/{control,lame}/<clip>.npy: float32 (frames, 18, 3) =
x, y (pixels of the clip video), confidence; keypoint order in NAMES (README.md written there). Resumable:
clips whose .npy exists are skipped. Test clips first, then val, then train.

    python scripts/pose_dlc_dataset.py --dataset PATH/cow_lameness_dataset [--out pose_keypoints_dlc] [--batch 64]
                                       [--limit N] [--shard K --shards N]
"""
import argparse
import csv
import queue
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from pose_prelabel import NAMES

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "fine_tuned"
DS = OUT = None  # set from --dataset / --out

README = """# DLC keypoints for cow_lameness_dataset

One file per clip: `{split}/{label}/{clip}.npy`, float32 array (frames, 18, 3) = x, y, confidence.
x, y are pixels of the clip video (same frame numbering as `<clip>.csv`, 0-based). Confidence is the
heatmap peak (0-1); points below ~0.3 are unreliable (often hidden legs).

Model: DeepLabCut 3 SuperAnimal-Quadruped HRNet-w32 fine-tuned on our 18-point skeleton with strong
augmentation ({snapshot}), run top-down on the dataset boxes
(`<clip>.csv`). Held-out test (30 frames, 13 cows): PCK@0.1 92.1 %, median error 0.024 x sqrt(box area).
Left/right = the cow's own sides. Made by `DLC_pose/scripts/pose_dlc_dataset.py`.

Keypoints (index: name):
{names}
"""


def load_runner(batch, device):
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
    d = MODEL
    snap = sorted(d.glob("snapshot-best-*.pt"))[-1]
    cfg = yaml.safe_load(open(d / "pytorch_config.yaml"))
    cfg["device"] = device
    return snap, get_pose_inference_runner(model_config=cfg, snapshot_path=str(snap), batch_size=batch,
                                           device=device, max_individuals=1)


def reader(clips, q, chunk):
    """decodes clips in a thread: puts (clip_row, frame_idx list, frames, boxes) chunks, then (row, None...)"""
    for r in clips:
        boxes = [[float(b[k]) for k in ("x1", "y1", "x2", "y2")]
                 for b in csv.DictReader(open(DS / r["split"] / r["label"] / f"{r['clip']}.csv"))]
        cap = cv2.VideoCapture(str(DS / r["split"] / r["label"] / f"{r['clip']}.mp4"))
        i, buf = 0, []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            buf.append(im[:, :, ::-1])
            i += 1
            if len(buf) == chunk:
                q.put((r, i - len(buf), buf, boxes)); buf = []
        if buf:
            q.put((r, i - len(buf), buf, boxes))
        q.put((r, None, i, boxes))
    q.put(None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="the lameness dataset folder (with metadata.csv)")
    ap.add_argument("--out", default="pose_keypoints_dlc", help="output folder")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (timing test)")
    ap.add_argument("--shard", type=int, default=0, help="this process takes clips shard, shard + shards, ...")
    ap.add_argument("--shards", type=int, default=1, help="parallel processes (decoding is CPU-bound)")
    a = ap.parse_args()
    global DS, OUT
    DS, OUT = Path(a.dataset), Path(a.out)
    rows = list(csv.DictReader(open(DS / "metadata.csv")))
    order = {"test": 0, "val": 1, "train": 2}
    rows.sort(key=lambda r: (order[r["split"]], r["clip"]))
    todo = [r for r in rows if not (OUT / r["split"] / r["label"] / f"{r['clip']}.npy").exists()]
    todo = todo[a.shard::a.shards]
    if a.limit:
        todo = todo[:a.limit]
    total = sum(int(r["frames"]) for r in todo)
    print(f"{len(todo)} of {len(rows)} clips to do, {total} frames", flush=True)
    snap, runner = load_runner(a.batch, a.device)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "README.md").write_text(README.replace("{snapshot}", snap.name).replace(
        "{names}", "\n".join(f"{i}: {n}" for i, n in enumerate(NAMES))))
    shutil.copy(DS / "metadata.csv", OUT / "metadata.csv")
    q = queue.Queue(maxsize=2)
    threading.Thread(target=reader, args=(todo, q, a.batch), daemon=True).start()
    t0, done, nclip, res = time.time(), 0, 0, {}
    while (item := q.get()) is not None:
        r, start, frames, boxes = item
        kp = res.setdefault(r["clip"], {})
        if start is None:  # clip finished
            n = frames
            arr = np.full((n, 18, 3), np.nan, np.float32)
            for i, k in kp.items():
                arr[i] = k
            d = OUT / r["split"] / r["label"]
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{r['clip']}.tmp.npy", arr)
            (d / f"{r['clip']}.tmp.npy").rename(d / f"{r['clip']}.npy")
            if len(boxes) != n:
                print(f"  {r['clip']}: {n} video frames, {len(boxes)} boxes", flush=True)
            del res[r["clip"]]
            nclip += 1
            if nclip % 20 == 0 or nclip == len(todo):
                el = time.time() - t0
                print(f"{nclip}/{len(todo)} clips, {done}/{total} frames, {done / el:.0f} fps, "
                      f"ETA {(total - done) / max(done / el, 1e-9) / 3600:.1f} h", flush=True)
            continue
        idx = [start + j for j in range(len(frames)) if start + j < len(boxes)]
        inp = []
        for i in idx:
            b = boxes[i]
            inp.append((np.ascontiguousarray(frames[i - start]),
                        {"bboxes": np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]]], float)}))
        for i, p in zip(idx, runner.inference(inp)):
            kp[i] = np.asarray(p["bodyparts"][0], np.float32)[:, :3]
        done += len(frames)


if __name__ == "__main__":
    main()
