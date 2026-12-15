"""
DINOv3 features of the cow crop in every frame of every clip, for the frozen-backbone lameness classifiers
(frozen_dino_train.py).

    python lameness_features.py --dataset DIR --out DIR [--model facebook/dinov3-vitb16-pretrain-lvd1689m]
                                [--size 224] [--batch 256] [--workers 6] [--device cuda] [--fp16/--no-fp16]

Portable: needs torch, transformers >= 4.56, opencv-python, numpy, and the exported dataset
(cow_lameness_dataset/ with metadata.csv and <clip>.mp4 + <clip>.csv).

Crop: a square around the box centre with side max(w, h) of the (5 %-grown) box, padded with black outside the
picture, so the cow's shape is not stretched; resized to SIZE, ImageNet-normalised. Per frame it stores
[CLS token, mean of the patch tokens] (2 x hidden size), float16.

Writes OUT/<split>/<label>/<clip>.npy (frames x 2D) and OUT/info.json. Resumable (one file per clip).
fp16 is for Volta and newer; on Pascal cards (P4, P40) use --no-fp16, their fp16 is slow.
"""

import argparse
import csv
import json
import os
from pathlib import Path

# one decoding thread per clip; must be set before OpenCV is imported
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crops(video, boxes: list, size: int) -> np.ndarray:
    """Square crops of every frame of a video, one per box row.

    Args:
        video: path of the clip
        boxes (list): (x1, y1, x2, y2) per frame
        size (int): output side in pixels

    Returns:
        np.ndarray: uint8 [T, size, size, 3] RGB crops
    """
    capture = cv2.VideoCapture(str(video))
    out = np.zeros((len(boxes), size, size, 3), np.uint8)
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        ok, image = capture.read()
        if not ok:
            raise RuntimeError(f"{video}: only {index} of {len(boxes)} frames")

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
        out[index] = cv2.cvtColor(cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    capture.release()
    return out


class Clips(torch.utils.data.Dataset):
    """The crops of one clip per item, decoded in the DataLoader workers.

    Args:
        rows (list): metadata rows of the clips
        ds (Path): dataset folder
        size (int): crop size
    """

    def __init__(self, rows, ds, size):
        self.rows = rows
        self.ds = ds
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        folder = self.ds / row["split"] / row["label"]
        with open(folder / f"{row['clip']}.csv") as file:
            boxes = [[float(box[column]) for column in ("x1", "y1", "x2", "y2")] for box in csv.DictReader(file)]
        return row, crops(folder / f"{row['clip']}.mp4", boxes, self.size)


def main(args: argparse.Namespace):
    """Extracts and saves the features of every clip that is not done yet."""
    from transformers import AutoModel

    dataset = Path(args.dataset)
    out = Path(args.out)
    with open(dataset / "metadata.csv") as file:
        rows = list(csv.DictReader(file))
    todo = [row for row in rows if not (out / row["split"] / row["label"] / f"{row['clip']}.npy").exists()]
    print(len(rows), "clips,", len(rows) - len(todo), "already done", flush=True)

    model = AutoModel.from_pretrained(args.model).to(args.device).eval()
    num_registers = getattr(model.config, "num_register_tokens", 0)
    out.mkdir(parents=True, exist_ok=True)
    (out / "info.json").write_text(json.dumps(dict(model=args.model, size=args.size, dim=2 * model.config.hidden_size,
                                                   layout="[cls, patch_mean]", crop="square max(w,h) of grown box")))
    mean = torch.tensor(MEAN, device=args.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=args.device).view(1, 3, 1, 1)

    if args.workers:
        prefetch_factor = 2
    else:
        prefetch_factor = None
    loader = torch.utils.data.DataLoader(Clips(todo, dataset, args.size), batch_size=None, shuffle=False,
                                         num_workers=args.workers, prefetch_factor=prefetch_factor)
    for count, (row, images) in enumerate(loader, 1):
        features = []
        for first in range(0, len(images), args.batch):
            batch = torch.as_tensor(images[first:first + args.batch]).to(args.device).permute(0, 3, 1, 2).float().div_(255)
            batch = (batch - mean) / std
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16 and args.device != "cpu"):
                hidden = model(pixel_values=batch).last_hidden_state
            # [CLS token, mean of the patch tokens] (the register tokens are skipped)
            frame_features = torch.cat([hidden[:, 0], hidden[:, 1 + num_registers:].mean(1)], 1)
            features.append(frame_features.float().cpu().numpy().astype(np.float16))

        folder = out / row["split"] / row["label"]
        folder.mkdir(parents=True, exist_ok=True)
        temporary = folder / f"{row['clip']}.tmp.npy"
        np.save(temporary, np.concatenate(features))
        temporary.rename(folder / f"{row['clip']}.npy")
        if count % 100 == 0:
            print(count, len(todo), flush=True)
    print("done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    main(args)
