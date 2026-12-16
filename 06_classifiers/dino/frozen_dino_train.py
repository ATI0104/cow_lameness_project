"""
Lameness classifier on per-frame DINOv3 features (lameness_features.py): a temporal head over a window of
frames, control (0) vs lame (1). Small enough for any GPU (P4 fine) or even the CPU.

    python frozen_dino_train.py --features DIR --dataset DIR --head transformer [--epochs 40] [--name RUN]

Heads (--head):
    lstm          bidirectional LSTM, mean + max pooled over time
    transformer   transformer encoder (--layers, default 2) with a CLS token and a learned time embedding

Training samples random windows of WINDOW frames taken every STRIDE source frames (default 32 x 2 = 2.56 s at
25 fps, about two strides of a walking cow), roughly one window per WINDOW * STRIDE frames of each clip per epoch.
Clips shorter than a window are padded and masked. Evaluation slides windows (half overlap) over every clip and
averages the probabilities per clip, per source video and per cow. The best epoch is picked on the validation
clip AUC; test metrics are reported for that epoch, also per source (clinical / induced).

Head and summary are also used by lameness_finetune.py.
Writes runs/lameness/<name>/{metrics.json, test_clips.csv, best.pt, log.csv}.
"""

import argparse
import csv
import json
import math
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from pathlib import Path


def auc(labels, probs) -> float:
    """ROC AUC from the ranks (ties get the average rank); nan if only one class is present."""
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    positives = probs[labels == 1]
    negatives = probs[labels == 0]
    if not len(positives) or not len(negatives):
        return float("nan")

    values = np.concatenate([positives, negatives])
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(order))
    sorted_values = values[order]
    # average ranks for ties
    first = 0
    while first < len(sorted_values):
        last = first
        while last + 1 < len(sorted_values) and sorted_values[last + 1] == sorted_values[first]:
            last += 1
        ranks[order[first:last + 1]] = (first + last) / 2 + 1
        first = last + 1

    num_positives = len(positives)
    return float((ranks[:num_positives].sum() - num_positives * (num_positives + 1) / 2) / (num_positives * len(negatives)))


def scores(labels, probs) -> dict:
    """AUC, balanced accuracy, accuracy, sensitivity and specificity (threshold 0.5)."""
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    predicted_lame = probs >= 0.5
    if (labels == 1).any():
        sensitivity = predicted_lame[labels == 1].mean()
    else:
        sensitivity = float("nan")
    if (labels == 0).any():
        specificity = (~predicted_lame[labels == 0]).mean()
    else:
        specificity = float("nan")
    return dict(n=int(len(labels)), auc=round(auc(labels, probs), 4),
                bal_acc=round(float((sensitivity + specificity) / 2), 4),
                acc=round(float((predicted_lame == labels).mean()), 4),
                sens=round(float(sensitivity), 4), spec=round(float(specificity), 4))


class Head(nn.Module):
    """Temporal head: a window of frame features -> lame logit.

    Args:
        kind (str): "lstm" or "transformer"
        dim (int): frame feature size
        window (int): frames per window (for the time embedding)
        hid (int): hidden size
        drop (float): dropout
        delta (bool): append the change from the previous frame to every frame feature
        layers (int): transformer encoder layers
        center (bool): subtract the window's mean feature
    """

    def __init__(self, kind, dim, window, hid=256, drop=0.3, delta=False, layers=2, center=False):
        super().__init__()
        self.kind = kind
        self.delta = delta
        self.center = center
        if delta:
            dim = 2 * dim
        self.inp = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(drop), nn.Linear(dim, hid), nn.GELU())
        if kind == "lstm":
            self.rnn = nn.LSTM(hid, hid // 2, num_layers=1, batch_first=True, bidirectional=True)
            out = 2 * hid
        else:
            self.cls = nn.Parameter(torch.zeros(1, 1, hid))
            self.pos = nn.Parameter(torch.randn(1, window + 1, hid) * 0.02)
            layer = nn.TransformerEncoderLayer(hid, 4, 2 * hid, drop, batch_first=True, norm_first=True,
                                               activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers)
            out = hid
        self.out = nn.Sequential(nn.LayerNorm(out), nn.Dropout(drop), nn.Linear(out, 1))

    def forward(self, x, mask):
        """x [B, T, D] frame features, mask [B, T] True = real frame -> [B] logits."""
        return self.out(self.embed(x, mask)).squeeze(1)

    def embed(self, x, mask):
        """Window representation (the input of self.out): [B, hid] (transformer) or [B, 2 * hid] (lstm)."""
        # subtract the window's mean feature (appearance of cow and scene): keep what changes
        if self.center:
            frame_mask = mask.unsqueeze(-1).to(x.dtype)
            window_mean = (x * frame_mask).sum(1, keepdim=True) / frame_mask.sum(1, keepdim=True).clamp(min=1)
            x = (x - window_mean) * frame_mask
        # change from the previous sampled frame: motion, not appearance
        if self.delta:
            difference = torch.zeros_like(x)
            difference[:, 1:] = (x[:, 1:] - x[:, :-1]) * (mask[:, 1:] & mask[:, :-1]).unsqueeze(-1)
            x = torch.cat([x, difference], -1)

        hidden = self.inp(x)
        if self.kind == "lstm":
            hidden, _ = self.rnn(hidden)
            frame_mask = mask.unsqueeze(-1).float()
            mean = (hidden * frame_mask).sum(1) / frame_mask.sum(1).clamp(min=1)
            maximum = hidden.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
            return torch.cat([mean, maximum], 1)

        hidden = torch.cat([self.cls.expand(len(hidden), -1, -1), hidden], 1)
        hidden = hidden + self.pos[:, :hidden.shape[1]]
        # the CLS token is never padding
        padding = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)
        return self.enc(hidden, src_key_padding_mask=padding)[:, 0]


def load(args: argparse.Namespace) -> tuple[list, dict]:
    """Loads the metadata rows and the features of every clip.

    Returns:
        tuple[list, dict]: metadata rows and {clip: [frames, D] float16 features}
    """
    with open(Path(args.dataset) / "metadata.csv") as file:
        rows = list(csv.DictReader(file))
    features = {}
    for row in rows:
        # read fully (about 3.5 GB for all clips): memory-mapping 4328 files hits the nodes' open-file limit
        clip_features = np.load(Path(args.features) / row["split"] / row["label"] / f"{row['clip']}.npy")
        # remove what stays constant in the clip (the cow's look, background): keep the motion
        if args.center:
            clip_features = (clip_features.astype(np.float32) - clip_features.astype(np.float32).mean(0)).astype(np.float16)
        features[row["clip"]] = clip_features
    return rows, features


def cv_folds(rows: list, k: int, seed: int) -> list[list]:
    """Splits the cows of train + val into k folds.

    Lame and control cows are dealt out separately, longest first, so every fold gets a similar amount of each.

    Args:
        rows (list): metadata rows
        k (int): number of folds
        seed (int): seed of the shuffle before sorting

    Returns:
        list[list]: the rows of each fold
    """
    # seconds of [control, lame] video per cow
    duration = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        duration[row["cow_id"]][row["label"] == "lame"] += float(row["duration_s"])

    rng = random.Random(seed)
    fold_of = {}
    fold_load = [[0.0, 0.0] for _ in range(k)]
    for lame in (True, False):
        cows = [cow for cow, seconds in duration.items() if (seconds[1] > seconds[0]) == lame]
        rng.shuffle(cows)
        for cow in sorted(cows, key=lambda cow: -sum(duration[cow])):
            fold = min(range(k), key=lambda index: fold_load[index][lame])
            fold_of[cow] = fold
            fold_load[fold][0] += duration[cow][0]
            fold_load[fold][1] += duration[cow][1]
    return [[row for row in rows if fold_of[row["cow_id"]] == index] for index in range(k)]


def window(features: np.ndarray, start: int, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    """One window of args.window frames every args.stride frames from start, zero-padded past the clip's end.

    Returns:
        tuple[np.ndarray, np.ndarray]: [window, D] features and [window] mask of the real frames
    """
    indices = np.arange(start, start + args.window * args.stride, args.stride)
    keep = indices < len(features)
    x = np.zeros((args.window, features.shape[1]), np.float32)
    x[keep] = features[indices[keep]]
    return x, keep


def train_batches(rows: list, features: dict, args: argparse.Namespace, rng: random.Random):
    """Random training windows, about one per window span of each clip, in shuffled batches.

    The stride of each window is drawn from stride +- stride_jitter.

    Yields:
        tuple: (features [B, T, D], mask [B, T], labels [B])
    """
    span = args.window * args.stride
    items = []
    for row in rows:
        num_frames = len(features[row["clip"]])
        for _ in range(max(1, round(num_frames / span))):
            if args.stride_jitter == 0:
                stride = args.stride
            else:
                stride = rng.choice(range(max(1, args.stride - args.stride_jitter), args.stride + args.stride_jitter + 1))
            items.append((row, rng.randrange(max(1, num_frames - stride * args.window + 1)), stride))
    rng.shuffle(items)

    for first in range(0, len(items), args.batch):
        xs = []
        masks = []
        labels = []
        for row, start, stride in items[first:first + args.batch]:
            clip_features = features[row["clip"]]
            indices = np.arange(start, start + args.window * stride, stride)
            keep = indices < len(clip_features)
            x = np.zeros((args.window, clip_features.shape[1]), np.float32)
            x[keep] = clip_features[indices[keep]]
            xs.append(x)
            masks.append(keep)
            labels.append(float(row["label"] == "lame"))
        yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(masks)), torch.tensor(labels)


@torch.no_grad()
def evaluate(model, rows: list, features: dict, args: argparse.Namespace, device) -> list[dict]:
    """Clip predictions: the mean probability over half-overlapping windows.

    Args:
        model: a Head, or a list of heads whose probabilities are averaged (fold ensemble)
        rows (list): metadata rows of the clips
        features (dict): {clip: features}
        args (argparse.Namespace): window and stride
        device: torch device

    Returns:
        list[dict]: one prediction per clip (clip, cow_id, source, video, camera, label, prob, windows)
    """
    if isinstance(model, (list, tuple)):
        models = model
    else:
        models = [model]
    for single_model in models:
        single_model.eval()
    span = args.window * args.stride
    hop = max(1, span // 2)

    probs = defaultdict(list)
    xs = []
    masks = []
    owners = []

    def flush():
        """Scores the collected windows and adds their probabilities to their clips."""
        if not xs:
            return
        x = torch.from_numpy(np.stack(xs)).to(device)
        mask = torch.from_numpy(np.stack(masks)).to(device)
        window_probs = torch.stack([torch.sigmoid(single_model(x, mask)) for single_model in models]).mean(0)
        for owner, prob in zip(owners, window_probs.cpu().numpy()):
            probs[owner].append(float(prob))
        xs.clear()
        masks.clear()
        owners.clear()

    for index, row in enumerate(rows):
        clip_features = features[row["clip"]]
        for start in range(0, max(1, len(clip_features) - span + 1), hop):
            x, keep = window(clip_features, start, args)
            xs.append(x)
            masks.append(keep)
            owners.append(index)
            if len(xs) >= 512:
                flush()
    flush()

    out = []
    for index, row in enumerate(rows):
        out.append(dict(clip=row["clip"], cow_id=row["cow_id"], source=row["source"], video=row["source_video"],
                        camera=row["camera"], label=int(row["label"] == "lame"), prob=float(np.mean(probs[index])),
                        windows=len(probs[index])))
    return out


def summary(preds: list[dict]) -> dict:
    """Scores per clip, per source video and per cow (mean probability per group and label), and per source
    and camera on the clips."""
    result = {"clip": scores([pred["label"] for pred in preds], [pred["prob"] for pred in preds])}
    for level in ("video", "cow_id"):
        groups = defaultdict(list)
        for pred in preds:
            groups[pred[level], pred["label"]].append(pred["prob"])
        result[level.replace("_id", "")] = scores([key[1] for key in groups], [np.mean(group) for group in groups.values()])
    for key in ("source", "camera"):
        for value in sorted({pred[key] for pred in preds}):
            subset = [pred for pred in preds if pred[key] == value]
            result[f"clip_{value}"] = scores([pred["label"] for pred in subset], [pred["prob"] for pred in subset])
    return result


def fit(train: list, val: list, features: dict, args: argparse.Namespace, device, dim: int, checkpoint: Path,
        tag="") -> tuple:
    """Trains one head and keeps the epoch with the best validation clip AUC.

    Args:
        train (list): training rows
        val (list): validation rows
        features (dict): {clip: features}
        args (argparse.Namespace): the command line arguments
        device: torch device
        dim (int): feature size
        checkpoint (Path): where the best epoch is saved
        tag: fold number for the log

    Returns:
        tuple: (model with the best epoch's weights, log rows)
    """
    rng = random.Random(args.seed)
    model = Head(args.head, dim, args.window, args.hidden, args.dropout, args.delta, args.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    windows_per_epoch = sum(max(1, round(len(features[row["clip"]]) / (args.window * args.stride))) for row in train)
    steps_per_epoch = math.ceil(windows_per_epoch / args.batch)
    total = steps_per_epoch * args.epochs

    def learning_rate_factor(step: int) -> float:
        """One epoch of linear warm-up, then cosine decay to 0."""
        return min(1, (step + 1) / steps_per_epoch) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    best = -1
    log = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.time()
        total_loss = 0.0
        num_batches = 0
        for x, mask, labels in train_batches(train, features, args, rng):
            x = x.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            if args.noise:
                x = x + args.noise * torch.randn_like(x)
            loss = F.binary_cross_entropy_with_logits(model(x, mask), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            num_batches += 1

        val_scores = summary(evaluate(model, val, features, args, device))
        log.append(dict(fold=tag, epoch=epoch, loss=round(total_loss / num_batches, 4), val_auc=val_scores["clip"]["auc"],
                        val_bal_acc=val_scores["clip"]["bal_acc"], val_cow_auc=val_scores["cow"]["auc"],
                        sec=round(time.time() - start, 1)))
        print(log[-1], flush=True)
        if val_scores["clip"]["auc"] > best:
            best = val_scores["clip"]["auc"]
            torch.save(dict(model=model.state_dict(), args=vars(args), epoch=epoch, dim=dim), checkpoint)

    model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
    return model, log


def main(args: argparse.Namespace):
    """Trains (one model, or one per fold with --folds), evaluates on the test clips and writes the results."""
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() or args.device == "cpu":
        device = args.device
    else:
        device = "cpu"
    rows, features = load(args)
    if args.camera:
        rows = [row for row in rows if row["camera"] == args.camera]
    if args.source:
        rows = [row for row in rows if row["source"] == args.source]
    split = {name: [row for row in rows if row["split"] == name] for name in ("train", "val", "test")}
    dim = next(iter(features.values())).shape[1]
    out = Path(args.out) / (args.name or args.head)
    out.mkdir(parents=True, exist_ok=True)
    print({name: len(split_rows) for name, split_rows in split.items()}, "clips; dim", dim, "device", device,
          f"center={args.center} delta={args.delta} window={args.window}x{args.stride} folds={args.folds}", flush=True)

    result = dict(args=vars(args))
    if args.folds:
        pool = split["train"] + split["val"]
        folds = cv_folds(pool, args.folds, args.seed)
        models = []
        log = []
        cv_preds = []
        for index, fold in enumerate(folds):
            fold_clips = {row["clip"] for row in fold}
            fold_train = [row for row in pool if row["clip"] not in fold_clips]
            fold_model, fold_log = fit(fold_train, fold, features, args, device, dim, out / f"fold{index}.pt", tag=index)
            models.append(fold_model)
            log += fold_log
            # out-of-fold predictions
            cv_preds += evaluate(fold_model, fold, features, args, device)
        # every train + val cow scored once, by the model that didn't see it
        result["cv"] = summary(cv_preds)
        result["cv_folds"] = [max((row for row in log if row["fold"] == index), key=lambda row: row["val_auc"])
                              for index in range(args.folds)]
        model = models
    else:
        model, log = fit(split["train"], split["val"], features, args, device, dim, out / "best.pt")
        result["best_epoch"] = max(log, key=lambda row: row["val_auc"])["epoch"]
        result["val"] = summary(evaluate(model, split["val"], features, args, device))

    preds = evaluate(model, split["test"], features, args, device)
    result["test"] = summary(preds)
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    with open(out / "test_clips.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, list(preds[0]))
        writer.writeheader()
        writer.writerows(preds)
    with open(out / "log.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, list(log[0]))
        writer.writeheader()
        writer.writerows(log)

    if "cv" in result:
        print("cv", json.dumps({key: result["cv"][key]["auc"] for key in result["cv"]}))
    print("test", json.dumps(result["test"], indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--features", required=True)
    parser.add_argument("--dataset", required=True, help="folder with metadata.csv")
    parser.add_argument("--head", default="transformer", choices=["lstm", "transformer"])
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--stride-jitter", type=int, default=1, help="train: stride drawn from stride +- this")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--layers", type=int, default=2, help="transformer head: encoder layers")
    parser.add_argument("--noise", type=float, default=0.0, help="train: gaussian noise on the features")
    parser.add_argument("--center", action="store_true", help="subtract each clip's mean feature (appearance)")
    parser.add_argument("--delta", action="store_true", help="add frame-to-frame feature differences (motion)")
    parser.add_argument("--folds", type=int, default=0, help="k-fold CV by cow over train+val; test = fold ensemble")
    parser.add_argument("--camera", choices=["static", "handheld"], help="only clips from this camera type")
    parser.add_argument("--source", choices=["clinical", "induced"], help="only clips from this source")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/lameness")
    parser.add_argument("--name")
    args = parser.parse_args()
    main(args)
