"""Zero-shot DeepLabCut SuperAnimal-Quadruped (hrnet_w32, all 39 of its keypoints, no fine-tuning) on the
embedded frames (every --stride-th frame, as lameness_explain.py uses them) of one split of
../cow_lameness_dataset, top-down on the dataset boxes (<clip>.csv).

Output ../pose_keypoints_sa39/{split}/{label}/<clip>.npy: float32 (frames, 39, 3) = x, y (pixels of the clip
video), confidence; NaN on the frames that were not run. Order = SA_NAMES. Resumable (existing .npy skipped).
Runs fine on the CPU (~13 frames/s with 16 threads, batch 32).

    ../.venv-dlc/bin/python pose_superanimal_dataset.py [--split test] [--stride 4] [--device cpu] [--limit N]
"""
import argparse
import csv
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "cow_lameness_dataset"
OUT = ROOT / "pose_keypoints_sa39"
SA_NAMES = ["nose", "upper_jaw", "lower_jaw", "mouth_end_right", "mouth_end_left", "right_eye", "right_earbase",
            "right_earend", "right_antler_base", "right_antler_end", "left_eye", "left_earbase", "left_earend",
            "left_antler_base", "left_antler_end", "neck_base", "neck_end", "throat_base", "throat_end",
            "back_base", "back_end", "back_middle", "tail_base", "tail_end", "front_left_thai", "front_left_knee",
            "front_left_paw", "front_right_thai", "front_right_knee", "front_right_paw", "back_left_paw",
            "back_left_thai", "back_right_thai", "back_left_knee", "back_right_knee", "back_right_paw",
            "belly_bottom", "body_middle_right", "body_middle_left"]

README = """# SuperAnimal-Quadruped keypoints (zero-shot, 39 points)

One file per clip: `{split}/{label}/{clip}.npy`, float32 (frames, 39, 3) = x, y, confidence, x/y in pixels of
the clip video (frame numbering of `<clip>.csv`). Only every {stride}th frame was run (the frames
lameness_explain.py embeds); the others are NaN. Model: DeepLabCut 3 SuperAnimal-Quadruped HRNet-w32 as
released (not fine-tuned on our cows), top-down on the dataset boxes. Its left/right labels are not reliable
on our cows. Antler points are meaningless for cattle. Made by `Cow Detection/pose_superanimal_dataset.py`.

Keypoints (index: name):
{names}
"""


def load_runner(batch, device):
    from deeplabcut.pose_estimation_pytorch import modelzoo
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
    from deeplabcut.pose_estimation_pytorch.modelzoo.utils import update_config
    cfg = modelzoo.load_super_animal_config(super_animal="superanimal_quadruped", model_name="hrnet_w32",
                                            detector_name="fasterrcnn_resnet50_fpn_v2")
    cfg = update_config(cfg, 1, device)
    cfg["metadata"]["individuals"] = ["animal0"]
    assert cfg["metadata"]["bodyparts"] == SA_NAMES
    snap = modelzoo.get_super_animal_snapshot_path(dataset="superanimal_quadruped", model_name="hrnet_w32")
    return get_pose_inference_runner(model_config=cfg, snapshot_path=snap, batch_size=batch, device=device,
                                     max_individuals=1)


def reader(clips, q, chunk, stride):
    """decodes in a thread: puts (row, [(frame_idx, rgb, box)...]) chunks, then (row, n_frames) per clip"""
    for r in clips:
        boxes = [[float(b[k]) for k in ("x1", "y1", "x2", "y2")]
                 for b in csv.DictReader(open(DS / r["split"] / r["label"] / f"{r['clip']}.csv"))]
        cap = cv2.VideoCapture(str(DS / r["split"] / r["label"] / f"{r['clip']}.mp4"))
        i, buf = 0, []
        while True:
            if i % stride:
                if not cap.grab():
                    break
            else:
                ok, im = cap.read()
                if not ok:
                    break
                if i < len(boxes):
                    buf.append((i, np.ascontiguousarray(im[:, :, ::-1]), boxes[i]))
                if len(buf) == chunk:
                    q.put((r, buf)); buf = []
            i += 1
        if buf:
            q.put((r, buf))
        q.put((r, i))
    q.put(None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rows = sorted((r for r in csv.DictReader(open(DS / "metadata.csv")) if r["split"] == a.split),
                  key=lambda r: r["clip"])
    todo = [r for r in rows if not (OUT / r["split"] / r["label"] / f"{r['clip']}.npy").exists()]
    if a.limit:
        todo = todo[:a.limit]
    total = sum((int(r["frames"]) + a.stride - 1) // a.stride for r in todo)
    print(f"{len(todo)} of {len(rows)} {a.split} clips to do, ~{total} frames", flush=True)
    if a.device == "cpu":
        import torch
        torch.set_num_threads(max(1, (__import__("os").cpu_count() or 2) - 1))
    runner = load_runner(a.batch, a.device)
    OUT.mkdir(exist_ok=True)
    (OUT / "README.md").write_text(README.replace("{stride}", str(a.stride)).replace(
        "{names}", "\n".join(f"{i}: {n}" for i, n in enumerate(SA_NAMES))))
    q = queue.Queue(maxsize=3)
    threading.Thread(target=reader, args=(todo, q, a.batch, a.stride), daemon=True).start()
    t0, done, nclip, res = time.time(), 0, 0, {}
    while (item := q.get()) is not None:
        r, x = item
        kp = res.setdefault(r["clip"], {})
        if isinstance(x, int):  # clip finished, x = its frame count
            arr = np.full((x, 39, 3), np.nan, np.float32)
            for i, k in kp.items():
                arr[i] = k
            d = OUT / r["split"] / r["label"]
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{r['clip']}.tmp.npy", arr)
            (d / f"{r['clip']}.tmp.npy").rename(d / f"{r['clip']}.npy")
            del res[r["clip"]]
            nclip += 1
            if nclip % 20 == 0 or nclip == len(todo):
                el = time.time() - t0
                print(f"{nclip}/{len(todo)} clips, {done}/{total} frames, {done / el:.1f} fps, "
                      f"ETA {(total - done) / max(done / el, 1e-9) / 60:.0f} min", flush=True)
            continue
        inp = [(im, {"bboxes": np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]]], float)}) for _, im, b in x]
        for (i, _, _), p in zip(x, runner.inference(inp)):
            kp[i] = np.asarray(p["bodyparts"][0], np.float32)[:, :3]
        done += len(x)


if __name__ == "__main__":
    main()
