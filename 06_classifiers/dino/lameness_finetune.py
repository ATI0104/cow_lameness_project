"""
End-to-end lameness classifier: DINOv3 (top blocks fine-tuned) + the transformer head of frozen_dino_train.py
over a window of frames, control (0) vs lame (1).

    python lameness_finetune.py --crops DIR [--unfreeze 4] [--epochs 15] [--batch 2 --accum 8] [--name RUN]
    python lameness_finetune.py --crops DIR --bench   # memory and speed of one training step, then exit

Input: cow crop videos from lameness_crops.py (CROPS/<split>/<label>/<clip>.mp4 + metadata.csv), default 720 px
(45 x 45 patches). Per frame the backbone gives [CLS, mean of the patch tokens] (as in lameness_features.py), the
head (Head from frozen_dino_train.py) classifies the window.

Training: random windows of WINDOW frames every STRIDE frames (default 16 x 4 = 2.56 s at 25 fps, about two
strides of a walking cow; stride jittered by +-1), about one window per WINDOW * STRIDE frames of a clip per
epoch. One augmentation per window, the same for all its frames (random crop / scale, horizontal flip,
brightness / contrast / saturation), so the motion between frames is untouched. Only the top --unfreeze blocks
(and the final norm) of the backbone train, with layer-wise lr decay; frozen blocks build no autograd graph.
bf16 autocast, gradient checkpointing.

Options:
    --mask-legs P     with probability P (drawn anew for every window, every epoch, whatever the clip's source)
                      the lower legs (knee -> hoof segments + discs at knees and hooves, from the DLC keypoints of
                      ../pose_keypoints_dlc mapped into the crop with the boxes of ../cow_lameness_dataset) are
                      greyed out frame by frame, before the augmentation: no claw / hoof appearance, but the legs'
                      moving outline stays.
    --adv S           adversarial identity head with gradient reversal (DANN), scale ramped up to S
    --adv-target      what the adversary recognises (given the lame label): the cow, the source video or the
                      source (clinical vs induced)
    --adv-at frame    the adversary reads every frame's backbone feature (layer-normed, + the lame label) instead
                      of the head's window representation, so the reversed gradient goes straight into the
                      trained backbone blocks.

Evaluation: every STRIDE-th frame of a clip is embedded once, windows slide with half overlap, window
probabilities are averaged per clip, then per video and per cow (as frozen_dino_train.py). The best epoch on
validation clip AUC is kept; test is scored with it.

Importing this file sets the OpenCV decode options (one thread). Model, evaluate, clip_lengths, read_frames and
to_input are used by the explain, pipeline and evaluation scripts.
Writes OUT/<name>/{best.pt (head + trained backbone blocks), last.pt, metrics.json, test_clips.csv, log.csv}.
"""

import argparse
import csv
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

# one decoding thread per data-loader worker: the workers are the parallelism
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")
import cv2  # noqa: E402
cv2.setNumThreads(1)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from frozen_dino_train import Head, summary  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
ROOT = Path(__file__).resolve().parent.parent
LOWER_LEGS = [(9, 10), (11, 12), (13, 14), (16, 17)]  # knee -> hoof (lameness_explain.NAMES)
GREY = (np.array([0.485, 0.456, 0.406]) * 255).round().astype(np.uint8)  # normalises to 0


def read_frames(path, frame_indices, size: int) -> np.ndarray:
    """Reads some frames of a crop video.

    Args:
        path: crop video
        frame_indices: sorted frame indices (all < clip length)
        size (int): output size (frames of another size are resized)

    Returns:
        np.ndarray: RGB uint8 [len(frame_indices), size, size, 3]
    """
    capture = cv2.VideoCapture(str(path))
    out = np.zeros((len(frame_indices), size, size, 3), np.uint8)
    if not len(frame_indices):
        return out

    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_indices[0]))
    position = int(frame_indices[0])
    count = 0
    wanted = set(int(index) for index in frame_indices)
    while count < len(frame_indices):
        ok, image = capture.read()
        if not ok:
            raise RuntimeError(f"{path}: frame {position} unreadable")
        if position in wanted:
            if image.shape[0] != size:
                image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            out[count] = image[:, :, ::-1]
            count += 1
        position += 1
    capture.release()
    return out


def augment(frames: np.ndarray, rng: random.Random, size: int) -> np.ndarray:
    """One random crop / scale and flip for the whole window.

    Args:
        frames (np.ndarray): [T, H, W, 3] window
        rng (random.Random): the window's generator
        size (int): output size

    Returns:
        np.ndarray: [T, size, size, 3]
    """
    height = frames.shape[1]
    # zoom in a bit: the box already hugs the cow
    scale = rng.uniform(0.75, 1.0)
    crop_side = int(round(height * scale))
    top = rng.randrange(height - crop_side + 1)
    left = rng.randrange(height - crop_side + 1)

    out = np.empty((len(frames), size, size, 3), np.uint8)
    for index, image in enumerate(frames):
        image = image[top:top + crop_side, left:left + crop_side]
        if crop_side != size:
            out[index] = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        else:
            out[index] = image
    # left / right lame legs both count as lame
    if rng.random() < 0.5:
        out = out[:, :, ::-1]
    return np.ascontiguousarray(out)


def crop_keypoints_all(row: dict, size: int, kp_dir, ds_dir) -> np.ndarray | None:
    """DLC keypoints of every frame of a clip in crop pixels (the crop of lameness_crops).

    Args:
        row (dict): metadata row of the clip
        size (int): crop size
        kp_dir: keypoint folder
        ds_dir: dataset folder with the box CSVs

    Returns:
        np.ndarray | None: [n, 18, 2]; None if the clip has no keypoints
    """
    path = Path(kp_dir) / row["split"] / row["label"] / f"{row['clip']}.npy"
    if not path.exists():
        return None

    keypoints = np.load(path)[..., :2].astype(np.float32)
    with open(Path(ds_dir) / row["split"] / row["label"] / f"{row['clip']}.csv") as file:
        boxes = np.array([[float(box[column]) for column in ("x1", "y1", "x2", "y2")] for box in csv.DictReader(file)])
    num_frames = min(len(keypoints), len(boxes))
    keypoints = keypoints[:num_frames]
    boxes = boxes[:num_frames]

    # the square crop around the box centre, side = the longer box side
    center_x = (boxes[:, 0] + boxes[:, 2]) / 2
    center_y = (boxes[:, 1] + boxes[:, 3]) / 2
    longer_side = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    left = np.round(center_x - longer_side / 2)
    top = np.round(center_y - longer_side / 2)
    scale = (size / np.maximum(np.round(longer_side), 1))[:, None]
    return np.stack([(keypoints[..., 0] - left[:, None]) * scale, (keypoints[..., 1] - top[:, None]) * scale], -1)


def lower_leg_mask(keypoints: np.ndarray, size: int) -> np.ndarray:
    """Mask of the lower legs: knee -> hoof lines and discs at the knees and hooves (as lameness_explain)."""
    mask = np.zeros((size, size), np.uint8)
    disc_radius = int(0.06 * size)  # lameness_explain R_DISC
    line_half_width = int(0.04 * size)  # lameness_explain R_LINE
    for knee, hoof in LOWER_LEGS:
        if np.isfinite(keypoints[[knee, hoof]]).all():
            knee_point = tuple(int(value) for value in keypoints[knee].round())
            hoof_point = tuple(int(value) for value in keypoints[hoof].round())
            cv2.line(mask, knee_point, hoof_point, 1, 2 * line_half_width)
            cv2.circle(mask, knee_point, disc_radius, 1, -1)
            cv2.circle(mask, hoof_point, disc_radius, 1, -1)
    return mask.astype(bool)


def adv_key(row: dict, args) -> str:
    """What the adversary has to recognise: the cow, the source or the source video."""
    target = getattr(args, "adv_target", "cow")
    if target == "cow":
        return row["cow_id"]
    if target == "source":
        return row["source"]
    return row["source_video"]


class TrainWindows(torch.utils.data.Dataset):
    """Training windows, decoded and augmented in the DataLoader workers.

    Args:
        items (list): (row, clip length, start frame, stride, seed) per window, from epoch_items
        root (Path): crop folder
        a: the command line arguments
    """

    def __init__(self, items, root, a):
        self.items = items
        self.root = root
        self.a = a
        self.adv = {key: index for index, key in enumerate(getattr(a, "adv_keys", None) or [])}
        self.kp = {}  # per worker cache: clip -> keypoints in crop pixels

    def mask_legs(self, frames: np.ndarray, row: dict, frame_indices: np.ndarray) -> np.ndarray:
        """Greys out the lower legs frame by frame (unchanged if the clip has no keypoints)."""
        if row["clip"] not in self.kp:
            self.kp[row["clip"]] = crop_keypoints_all(row, self.a.size, self.a.kp_dir, self.a.ds_dir)
        keypoints = self.kp[row["clip"]]
        if keypoints is None:
            return frames
        for position, index in enumerate(frame_indices):
            if index < len(keypoints):
                frames[position][lower_leg_mask(keypoints[index], frames.shape[1])] = GREY
        return frames

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        row, num_frames, start, stride, seed = self.items[index]
        frame_indices = np.arange(start, start + self.a.window * stride, stride)
        keep = frame_indices < num_frames
        frames = read_frames(self.root / row["split"] / row["label"] / f"{row['clip']}.mp4", frame_indices[keep], self.a.size)
        # own generator, so the augmentation draws stay as without masking
        if getattr(self.a, "mask_legs", 0) > 0 and random.Random(seed ^ 0x5EED).random() < self.a.mask_legs:
            frames = self.mask_legs(frames, row, frame_indices[keep])
        frames = augment(frames, random.Random(seed), self.a.size)

        x = np.zeros((self.a.window, self.a.size, self.a.size, 3), np.uint8)
        x[keep] = frames
        return (torch.from_numpy(x), torch.from_numpy(keep), torch.tensor(float(row["label"] == "lame")),
                torch.tensor(self.adv.get(adv_key(row, self.a), -1)))


class EvalClips(torch.utils.data.Dataset):
    """Every stride-th frame of one clip per item.

    Args:
        rows (list): metadata rows
        root (Path): crop folder
        lengths (dict): {clip: frames}
        a: the command line arguments (stride, size)
    """

    def __init__(self, rows, root, lengths, a):
        self.rows = rows
        self.root = root
        self.lengths = lengths
        self.a = a

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        frame_indices = np.arange(0, self.lengths[row["clip"]], self.a.stride)
        frames = read_frames(self.root / row["split"] / row["label"] / f"{row['clip']}.mp4", frame_indices, self.a.size)
        return index, torch.from_numpy(frames)


class GradReverse(torch.autograd.Function):
    """Identity forward, gradient x -scale backward (DANN)."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.scale * grad, None


class Model(nn.Module):
    """DINOv3 backbone (top blocks trainable), transformer head and the optional adversary.

    Args:
        a: the command line arguments (or a checkpoint's saved arguments)
    """

    def __init__(self, a):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(a.model)
        self.nreg = getattr(self.backbone.config, "num_register_tokens", 0)
        blocks = self.backbone.model.layer
        if a.unfreeze < 0:
            num_trained = len(blocks)
        else:
            num_trained = a.unfreeze
        # -1: everything trains, patch embedding included
        for parameter in self.backbone.parameters():
            parameter.requires_grad = a.unfreeze < 0
        self.trained = [blocks[index] for index in range(len(blocks) - num_trained, len(blocks))]
        trained_modules = list(self.trained)
        if num_trained:
            trained_modules.append(self.backbone.norm)
        for module in trained_modules:
            for parameter in module.parameters():
                parameter.requires_grad = True
        if a.grad_ckpt and num_trained:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        dim = 2 * self.backbone.config.hidden_size
        self.head = Head("transformer", dim, a.window, a.hidden, a.dropout, a.delta, a.layers, getattr(a, "center", False))

        # adversary: window representation or frame feature (+ the lame label) -> cow / video / source
        self.adv_at = getattr(a, "adv_at", "window")
        if getattr(a, "adv", 0) > 0:
            if self.adv_at == "frame":
                adversary_input = dim
                self.adv_norm = nn.LayerNorm(dim)
            else:
                adversary_input = a.hidden
            self.adv_head = nn.Sequential(nn.Linear(adversary_input + 1, a.hidden), nn.GELU(), nn.Dropout(a.dropout),
                                          nn.Linear(a.hidden, len(a.adv_keys)))

    def frames(self, x):
        """x [N, 3, S, S] normalised -> [N, 2D] frame features [CLS, patch mean]."""
        hidden = self.backbone(pixel_values=x).last_hidden_state
        return torch.cat([hidden[:, 0], hidden[:, 1 + self.nreg:].mean(1)], 1)

    def forward(self, x, mask, adv_scale=None, y=None):
        """x [B, T, 3, S, S], mask [B, T] -> logits [B] (and the adversary's logits if adv_scale is given).

        The adversary learns normally; head and backbone get its gradient reversed (x adv_scale), so they drop
        what identifies the cow beyond the label (the label is given to it: only within-class identity).
        """
        batch_size, window = mask.shape
        if self.head.delta:
            feature_size = self.head.inp[0].normalized_shape[0] // 2
        else:
            feature_size = self.head.inp[0].normalized_shape[0]
        features = torch.zeros(batch_size, window, feature_size, device=x.device, dtype=torch.float32)
        # padded frames are not run through the backbone
        frame_features = self.frames(x[mask]).float()
        features[mask] = frame_features
        window_representation = self.head.embed(features, mask)
        logit = self.head.out(window_representation).squeeze(1)
        if adv_scale is None:
            return logit

        # per frame: one prediction per real frame [N, classes], each with its window's label
        if self.adv_at == "frame":
            frame_labels = y.unsqueeze(1).expand(batch_size, window)[mask].unsqueeze(1)
            reversed_features = self.adv_norm(GradReverse.apply(frame_features, adv_scale))
            return logit, self.adv_head(torch.cat([reversed_features, frame_labels], 1))
        reversed_window = GradReverse.apply(window_representation, adv_scale)
        return logit, self.adv_head(torch.cat([reversed_window, y.unsqueeze(1)], 1))

    def param_groups(self, a) -> list[dict]:
        """Optimiser groups: head (and adversary) at lr_head, backbone blocks with layer-wise lr decay."""
        groups = [dict(params=list(self.head.parameters()), lr=a.lr_head, weight_decay=a.wd)]
        if hasattr(self, "adv_head"):
            adversary_parameters = list(self.adv_head.parameters())
            if hasattr(self, "adv_norm"):
                adversary_parameters += list(self.adv_norm.parameters())
            groups.append(dict(params=adversary_parameters, lr=a.lr_head, weight_decay=a.wd))
        if self.trained:
            groups.append(dict(params=list(self.backbone.norm.parameters()), lr=a.lr_backbone, weight_decay=a.wd))
            # top block: lr_backbone, then x layer_decay per block further down
            for depth, block in enumerate(reversed(self.trained)):
                groups.append(dict(params=list(block.parameters()), lr=a.lr_backbone * a.layer_decay ** depth,
                                   weight_decay=a.wd))
            # patch and register embeddings: below the lowest block
            if a.unfreeze < 0:
                groups.append(dict(params=[parameter for parameter in self.backbone.embeddings.parameters()
                                           if parameter.requires_grad],
                                   lr=a.lr_backbone * a.layer_decay ** len(self.trained), weight_decay=a.wd))
        return groups

    def trainable_state(self) -> dict:
        """Head and every trained backbone parameter (the frozen rest comes from the pretrained weights)."""
        names = {name for name, parameter in self.named_parameters() if parameter.requires_grad}
        return {key: value for key, value in self.state_dict().items() if key.startswith("head.") or key in names}


def to_input(x, device):
    """uint8 [..., S, S, 3] -> normalised float [..., 3, S, S] on the device."""
    x = x.to(device, non_blocking=True)
    x = x.movedim(-1, -3).float().div_(255)
    return (x - MEAN.to(device)) / STD.to(device)


def color_jitter(x, generator):
    """Brightness, contrast and saturation per window on [B, T, 3, S, S] in [0, 1] (before normalising)."""
    batch_size = x.shape[0]
    shape = (batch_size, 1, 1, 1, 1)
    brightness = 1 + (torch.rand(shape, generator=generator, device=x.device) - 0.5) * 0.4
    contrast = 1 + (torch.rand(shape, generator=generator, device=x.device) - 0.5) * 0.4
    saturation = 1 + (torch.rand(shape, generator=generator, device=x.device) - 0.5) * 0.4
    x = x * brightness
    mean = x.mean(dim=(1, 2, 3, 4), keepdim=True)
    x = (x - mean) * contrast + mean
    grey = x.mean(dim=2, keepdim=True)
    x = (x - grey) * saturation + grey
    return x.clamp_(0, 1)


def epoch_items(rows: list, lengths: dict, a, rng: random.Random) -> list[tuple]:
    """The training windows of one epoch, shuffled.

    Returns:
        list[tuple]: (row, clip length, start frame, stride, augmentation seed) per window
    """
    items = []
    span = a.window * a.stride
    for row in rows:
        num_frames = lengths[row["clip"]]
        for _ in range(max(1, round(num_frames / span))):
            stride = rng.randint(max(1, a.stride - a.stride_jitter), a.stride + a.stride_jitter)
            start = rng.randrange(max(1, num_frames - stride * (a.window - 1)))
            items.append((row, num_frames, start, stride, rng.randrange(2 ** 31)))
    rng.shuffle(items)
    return items


@torch.no_grad()
def evaluate(model, rows: list, root, lengths: dict, a, device) -> list[dict]:
    """Clip predictions: every stride-th frame embedded once, half-overlapping windows, mean probability.

    Returns:
        list[dict]: one prediction per clip (clip, cow_id, source, video, camera, label, prob, windows)
    """
    model.eval()
    if a.workers:
        prefetch_factor = 2
    else:
        prefetch_factor = None
    loader = torch.utils.data.DataLoader(EvalClips(rows, root, lengths, a), batch_size=None, shuffle=False,
                                         num_workers=a.workers, prefetch_factor=prefetch_factor)
    out = []
    for index, frames in loader:
        features = []
        for first in range(0, len(frames), a.eval_batch):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device != "cpu"):
                features.append(model.frames(to_input(frames[first:first + a.eval_batch], device)).float())
        features = torch.cat(features)

        num_frames = len(features)
        window = a.window
        starts = list(range(0, max(1, num_frames - window + 1), max(1, window // 2)))
        windows = torch.zeros(len(starts), window, features.shape[1], device=device)
        mask = torch.zeros(len(starts), window, dtype=torch.bool, device=device)
        for position, start in enumerate(starts):
            segment = features[start:start + window]
            windows[position, :len(segment)] = segment
            mask[position, :len(segment)] = True
        prob = torch.sigmoid(model.head(windows, mask)).mean().item()

        row = rows[index]
        out.append(dict(clip=row["clip"], cow_id=row["cow_id"], source=row["source"], video=row["source_video"],
                        camera=row["camera"], label=int(row["label"] == "lame"), prob=prob, windows=len(starts)))
    return out


def clip_lengths(rows: list, root) -> dict:
    """Number of frames of every clip's crop video."""
    lengths = {}
    for row in rows:
        capture = cv2.VideoCapture(str(root / row["split"] / row["label"] / f"{row['clip']}.mp4"))
        lengths[row["clip"]] = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
    return lengths


def bench(model, a, device):
    """One optimiser step per batch size: peak memory and frames/s, to pick --batch for a card."""
    optimizer = torch.optim.AdamW(model.param_groups(a))
    # from_pretrained leaves the backbone in eval mode, where HF skips gradient checkpointing
    model.train()
    for batch_size in (1, 2, 4, 6, 8, 12, 16):
        torch.cuda.reset_peak_memory_stats()
        x = torch.randint(0, 255, (batch_size, a.window, a.size, a.size, 3), dtype=torch.uint8)
        mask = torch.ones(batch_size, a.window, dtype=torch.bool)
        try:
            for _ in range(3):
                torch.cuda.synchronize()
                start = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.binary_cross_entropy_with_logits(model(to_input(x, device), mask.to(device)),
                                                              torch.ones(batch_size, device=device))
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
            seconds = time.time() - start
            print(f"batch {batch_size} windows ({batch_size * a.window} frames of {a.size}px): {seconds:.2f} s/step, "
                  f"{batch_size * a.window / seconds:.0f} frames/s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                  flush=True)
        except torch.OutOfMemoryError:
            print(f"batch {batch_size}: out of memory")
            break

    model.eval()
    frames = torch.randint(0, 255, (a.eval_batch, a.size, a.size, 3), dtype=torch.uint8)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.time()
            model.frames(to_input(frames, device))
            torch.cuda.synchronize()
    print(f"eval: {a.eval_batch / (time.time() - start):.0f} frames/s")


def write_csv(path: Path, rows: list[dict]):
    """Writes dicts as a CSV with the first row's keys as header."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(a):
    """Fine-tunes, keeps the best epoch on validation clip AUC and scores the test clips with it."""
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    root = Path(a.crops)
    torch.backends.cuda.matmul.allow_tf32 = True
    with open(root / "metadata.csv") as file:
        rows = list(csv.DictReader(file))

    # subset of the dataset, applied to train, val and test alike
    if a.views or a.cameras or a.sources:
        rows = [row for row in rows
                if (not a.views or row["view"] in a.views) and (not a.cameras or row["camera"] in a.cameras)
                and (not a.sources or row["source"] in a.sources)]
        print(f"subset views={a.views or 'all'} cameras={a.cameras or 'all'} sources={a.sources or 'all'}: "
              f"{len(rows)} clips", flush=True)
    # adversary classes: from the training clips of the subset
    if a.adv > 0:
        a.adv_keys = sorted({adv_key(row, a) for row in rows if row["split"] == "train"})
        print(f"adversary: {len(a.adv_keys)} training {a.adv_target}s, max scale {a.adv}", flush=True)

    model = Model(a).to(device)
    num_trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"trainable {num_trainable / 1e6:.1f} M params (backbone blocks {len(model.trained)}), size {a.size}, "
          f"window {a.window}x{a.stride}, device {device}", flush=True)
    if a.bench:
        return bench(model, a, device)

    # smoke test: a few clips per split and label
    if a.limit:
        limited = defaultdict(list)
        for row in rows:
            if len(limited[row["split"], row["label"]]) < a.limit:
                limited[row["split"], row["label"]].append(row)
        rows = [row for group in limited.values() for row in group]
    lengths = clip_lengths(rows, root)
    split = {name: [row for row in rows if row["split"] == name] for name in ("train", "val", "test")}
    print({name: len(split_rows) for name, split_rows in split.items()}, "clips", flush=True)
    out = Path(a.out) / (a.name or f"dinov3_ft{a.unfreeze}_{a.size}")
    out.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.AdamW(model.param_groups(a))
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    rng = random.Random(a.seed)
    span = a.window * a.stride
    windows_per_epoch = sum(max(1, round(lengths[row["clip"]] / span)) for row in split["train"])
    steps_per_epoch = math.ceil(windows_per_epoch / (a.batch * a.accum))
    total = steps_per_epoch * a.epochs
    warm = max(1, int(0.05 * steps_per_epoch * a.epochs))
    generator = torch.Generator(device=device).manual_seed(a.seed)
    best = -1.0
    log = []
    step = 0
    start_epoch = 1

    # exact resume: weights, optimizer, schedule step and generators
    if a.resume and (out / "last.pt").exists():
        checkpoint = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state"], strict=False)
        optimizer.load_state_dict(checkpoint["opt"])
        best = checkpoint["best"]
        log = checkpoint["log"]
        step = checkpoint["step"]
        start_epoch = checkpoint["epoch"] + 1
        rng.setstate(checkpoint["rng"])
        generator.set_state(checkpoint["gen"].to(generator.get_state().device))
        print(f"resumed from last.pt after epoch {checkpoint['epoch']} (step {step}, best val AUC {best:.4f})", flush=True)
    elif a.resume and (out / "best.pt").exists():
        # Older runs saved only best.pt (weights). Continue from it with a fresh optimizer: the schedule is put at
        # the end of that epoch and the window sampling generator is replayed, so later epochs draw the same
        # windows as an uninterrupted run would (augmentation / jitter generator not reproduced).
        checkpoint = torch.load(out / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state"], strict=False)
        with open(out / "log.csv") as file:
            log = [{key: (int(value) if key == "epoch" else float(value)) for key, value in row.items()}
                   for row in csv.DictReader(file) if int(row["epoch"]) <= checkpoint["epoch"]]
        best = max(row["val_auc"] for row in log)
        start_epoch = checkpoint["epoch"] + 1
        step = steps_per_epoch * checkpoint["epoch"]
        for _ in range(checkpoint["epoch"]):
            epoch_items(split["train"], lengths, a, rng)
        print(f"resumed from best.pt (weights only) after epoch {checkpoint['epoch']}: fresh optimizer, step {step}, "
              f"best val AUC {best:.4f}", flush=True)

    for epoch in range(start_epoch, a.epochs + 1):
        model.train()
        items = epoch_items(split["train"], lengths, a, rng)
        if a.workers:
            prefetch_factor = 4
        else:
            prefetch_factor = None
        loader = torch.utils.data.DataLoader(TrainWindows(items, root, a), batch_size=a.batch, shuffle=False,
                                             num_workers=a.workers, pin_memory=True, drop_last=True,
                                             prefetch_factor=prefetch_factor)
        start = time.time()
        total_loss = 0.0
        num_batches = 0
        adversary_loss = 0.0
        adversary_correct = 0
        adversary_count = 0

        for batch_index, (x, mask, labels, adversary_targets) in enumerate(loader):
            x = x.to(device, non_blocking=True).movedim(-1, -3).float().div_(255)
            x = (color_jitter(x, generator) - MEAN.to(device).unsqueeze(0)) / STD.to(device).unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device != "cpu"):
                if a.adv > 0:
                    # DANN ramp 0 -> adv over the run
                    adversary_scale = a.adv * (2 / (1 + math.exp(-10 * min(step / total, 1))) - 1)
                    logit, adversary_logits = model(x, mask.to(device), adversary_scale, labels.to(device))
                else:
                    logit = model(x, mask.to(device))
            loss = F.binary_cross_entropy_with_logits(logit.float(), labels.to(device)) / a.accum

            if a.adv > 0:
                adversary_targets = adversary_targets.to(device)
                # every real frame of a window carries the window's target
                if a.adv_at == "frame":
                    adversary_targets = adversary_targets.unsqueeze(1).expand(mask.shape)[mask.to(device)]
                batch_adversary_loss = F.cross_entropy(adversary_logits.float(), adversary_targets)
                loss = loss + batch_adversary_loss / a.accum
                adversary_loss += batch_adversary_loss.item()
                adversary_correct += int((adversary_logits.argmax(1) == adversary_targets).sum())
                adversary_count += len(adversary_targets)
            loss.backward()

            # the lameness loss alone
            if a.adv > 0:
                total_loss += (loss.item() - batch_adversary_loss.item() / a.accum) * a.accum
            else:
                total_loss += (loss.item() - 0) * a.accum
            num_batches += 1

            if (batch_index + 1) % a.accum == 0:
                nn.utils.clip_grad_norm_([parameter for parameter in model.parameters() if parameter.requires_grad], 1.0)
                # linear warm-up, then cosine decay
                factor = min(1, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1)))
                for group, base_lr in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base_lr * factor
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

            if num_batches % a.print_every == 0:
                frames_per_second = num_batches * a.batch * a.window / (time.time() - start)
                if a.adv > 0:
                    adversary_text = f" adv loss {adversary_loss / num_batches:.3f} acc {adversary_correct / max(adversary_count, 1):.3f}"
                else:
                    adversary_text = ""
                print(f"ep {epoch} batch {num_batches}/{len(loader)} loss {total_loss / num_batches:.4f}{adversary_text} "
                      f"{frames_per_second:.0f} frames/s", flush=True)

        train_seconds = time.time() - start
        val_scores = summary(evaluate(model, split["val"], root, lengths, a, device))
        log.append(dict(epoch=epoch, loss=round(total_loss / max(num_batches, 1), 4), val_auc=val_scores["clip"]["auc"],
                        val_bal_acc=val_scores["clip"]["bal_acc"], val_cow_auc=val_scores["cow"]["auc"],
                        train_min=round(train_seconds / 60, 1), total_min=round((time.time() - start) / 60, 1)))
        # adversary accuracy on the training windows (chance ~ 1 / classes)
        if a.adv > 0:
            log[-1].update(adv_loss=round(adversary_loss / max(num_batches, 1), 4),
                           adv_acc=round(adversary_correct / max(adversary_count, 1), 4),
                           adv_chance=round(1 / len(a.adv_keys), 4))
        print(log[-1], flush=True)
        write_csv(out / "log.csv", log)

        if not math.isnan(val_scores["clip"]["auc"]) and val_scores["clip"]["auc"] > best:
            best = val_scores["clip"]["auc"]
            torch.save(dict(state=model.trainable_state(), args=vars(a), epoch=epoch), out / "best.pt")
        torch.save(dict(state=model.trainable_state(), opt=optimizer.state_dict(), step=step, epoch=epoch, best=best,
                        log=log, rng=rng.getstate(), gen=generator.get_state(), args=vars(a)), out / "last.tmp")
        # atomic: a kill while saving keeps the old one
        os.replace(out / "last.tmp", out / "last.pt")
        # same schedule as --epochs, just cut short
        if a.stop_after and epoch >= a.stop_after:
            print(f"stopping after epoch {epoch} of the {a.epochs}-epoch schedule (--stop-after)", flush=True)
            break

    # the best epoch on the validation and test clips
    if (out / "best.pt").exists():
        state = torch.load(out / "best.pt", map_location=device)["state"]
        model.load_state_dict(state, strict=False)
    result = dict(args=vars(a), best_epoch=max(log, key=lambda row: row["val_auc"])["epoch"])
    result["val"] = summary(evaluate(model, split["val"], root, lengths, a, device))
    preds = evaluate(model, split["test"], root, lengths, a, device)
    result["test"] = summary(preds)
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    write_csv(out / "test_clips.csv", preds)
    print("test", json.dumps(result["test"], indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--crops", required=True, help="lameness_crops.py output (with metadata.csv)")
    parser.add_argument("--model", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    parser.add_argument("--size", type=int, default=720, help="input px (multiple of 16)")
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--stride-jitter", type=int, default=1)
    parser.add_argument("--unfreeze", type=int, default=4, help="top backbone blocks to train (0 frozen, -1 all)")
    parser.add_argument("--layers", type=int, default=2, help="head: transformer encoder layers")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--delta", action="store_true", help="head: add frame-to-frame feature differences")
    parser.add_argument("--adv", type=float, default=0.0,
                        help="adversarial identity head: max gradient-reversal scale (0 = off; ramped up DANN-style)")
    parser.add_argument("--adv-target", choices=["cow", "video", "source"], default="cow",
                        help="what the adversary recognises: the cow, the source video (recording session) "
                             "or the source (clinical / induced)")
    parser.add_argument("--adv-at", choices=["window", "frame"], default="window",
                        help="where the adversary reads: the head's window representation or every frame's backbone feature")
    parser.add_argument("--mask-legs", type=float, default=0.0,
                        help="train: probability per window of greying out the lower legs + hooves (DLC keypoints)")
    parser.add_argument("--kp-dir", default=str(ROOT / "pose_keypoints_dlc"), help="DLC keypoints (--mask-legs)")
    parser.add_argument("--ds-dir", default=str(ROOT / "cow_lameness_dataset"), help="dataset box CSVs (--mask-legs)")
    parser.add_argument("--center", action="store_true",
                        help="head: subtract each window's mean frame feature (as frozen_dino_train --center, per window)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--stop-after", type=int, default=0,
                        help="stop after this epoch but keep the --epochs learning-rate/adversary schedule (0 = run all)")
    parser.add_argument("--batch", type=int, default=2, help="windows per step")
    parser.add_argument("--accum", type=int, default=8, help="gradient accumulation steps")
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--layer-decay", type=float, default=0.8)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-batch", type=int, default=64, help="frames per backbone call when evaluating")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--views", nargs="+", choices=["side", "front_back"],
                        help="train/val/test only on clips of these views (metadata.csv `view`)")
    parser.add_argument("--cameras", nargs="+", choices=["static", "handheld"],
                        help="train/val/test only on clips from these cameras (metadata.csv `camera`)")
    parser.add_argument("--sources", nargs="+", choices=["clinical", "induced"],
                        help="train/val/test only on clips of these sources (metadata.csv `source`)")
    parser.add_argument("--limit", type=int, default=0, help="smoke test: clips per split x label")
    parser.add_argument("--bench", action="store_true", help="measure memory/speed of a training step and exit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/lameness_ft")
    parser.add_argument("--name")
    parser.add_argument("--resume", action="store_true", help="continue OUT/NAME from last.pt (or weights-only best.pt)")
    a = parser.parse_args()
    main(a)
