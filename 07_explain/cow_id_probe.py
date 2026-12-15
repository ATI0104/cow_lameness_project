"""
How much cow identity is in single DINOv3 frame features?

    python cow_id_probe.py --features DIR --dataset DIR [--out probe.json] [--device cuda]

A linear probe (softmax regression) learns the training cow from one frame's feature and the lame label (the
same input as the identity adversary of lameness_finetune.py, but per frame instead of per window). It is scored
on held-out source videos of the same cows, so it has to recognise the cow in another recording, not the
recording itself.

Frames as in the fine-tune: every 4th frame, non-overlapping windows of 16 of these frames. Two inputs:
    plain      the frame feature [CLS, patch mean] (what the head of the baseline sees)
    centered   the frame feature minus its window mean (what remains for center_delta's head)
Features: lameness_features.py output (frozen DINOv3, 224 px). Training split only; per cow, about a quarter of
its source videos (at least one, if it has two or more) are held out.
"""

import argparse
import csv
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict
from pathlib import Path

BATCH = 4096


def windows(features: np.ndarray, stride: int, window: int) -> list[np.ndarray]:
    """Splits the features of every stride-th frame into blocks of `window` frames.

    Args:
        features (np.ndarray): [n, D] features of every frame
        stride (int): frame step
        window (int): frames per block

    Returns:
        list[np.ndarray]: [window, D] blocks (a shorter last block is kept if it has at least window / 2 frames)
    """
    used = features[::stride].astype(np.float32)
    blocks = [used[start:start + window] for start in range(0, len(used), window)]
    return [block for block in blocks if len(block) >= window // 2]


def fit_eval(x_train: np.ndarray, y_train: np.ndarray, lame_train: np.ndarray, x_test: np.ndarray,
             y_test: np.ndarray, lame_test: np.ndarray, windows_test: list, num_cows: int, device: str,
             epochs: int = 30, seed: int = 0) -> dict:
    """Trains the linear probe and scores it on the held-out frames.

    Args:
        x_train (np.ndarray): [n, D] training frame features
        y_train (np.ndarray): [n] cow index
        lame_train (np.ndarray): [n] lame label (appended to the features)
        x_test (np.ndarray): [m, D] held-out frame features
        y_test (np.ndarray): [m] cow index
        lame_test (np.ndarray): [m] lame label
        windows_test (list): [m] window number of each held-out frame
        num_cows (int): number of classes
        device (str): torch device
        epochs (int): training epochs
        seed (int): torch seed

    Returns:
        dict: frame and window accuracy, test NLL, last training loss
    """
    torch.manual_seed(seed)
    # standardised with the training statistics, then the lame label as one more input
    mean = x_train.mean(0, keepdims=True)
    std = x_train.std(0, keepdims=True) + 1e-6
    x_train = torch.as_tensor((x_train - mean) / std, device=device)
    x_test = torch.as_tensor((x_test - mean) / std, device=device)
    x_train = torch.cat([x_train, torch.as_tensor(lame_train, device=device, dtype=torch.float32)[:, None]], 1)
    x_test = torch.cat([x_test, torch.as_tensor(lame_test, device=device, dtype=torch.float32)[:, None]], 1)
    y_train_tensor = torch.as_tensor(y_train, device=device)

    probe = torch.nn.Linear(x_train.shape[1], num_cows).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2)
    num_train = len(x_train)
    for epoch in range(epochs):
        order = torch.randperm(num_train, device=device)
        for first in range(0, num_train, BATCH):
            batch = order[first:first + BATCH]
            loss = F.cross_entropy(probe(x_train[batch]), y_train_tensor[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        logits = probe(x_test)
        frame_accuracy = float((logits.argmax(1).cpu().numpy() == y_test).mean())

        # window level: mean logit over the frames of a window
        frames_of_window = defaultdict(list)
        for index, window_number in enumerate(windows_test):
            frames_of_window[window_number].append(index)
        window_frames = list(frames_of_window.values())
        window_logits = torch.stack([logits[torch.as_tensor(frames, device=device)].mean(0) for frames in window_frames])
        window_labels = np.array([y_test[frames[0]] for frames in window_frames])
        window_accuracy = float((window_logits.argmax(1).cpu().numpy() == window_labels).mean())
        nll = float(F.cross_entropy(logits, torch.as_tensor(y_test, device=device)))

    return dict(frame_acc=round(frame_accuracy, 4), window_acc=round(window_accuracy, 4), test_nll=round(nll, 4),
                train_loss_last=round(loss.item(), 4))


def main(args: argparse.Namespace):
    """Builds the training and held-out frames, fits both probes and writes the results."""
    rng = random.Random(args.seed)
    features_dir = Path(args.features)
    with open(Path(args.dataset) / "metadata.csv") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == "train"]
    rows = [row for row in rows if (features_dir / "train" / row["label"] / f"{row['clip']}.npy").exists()]
    cows = sorted({row["cow_id"] for row in rows})
    cow_index = {cow: index for index, cow in enumerate(cows)}

    # per cow, about a quarter of its source videos are held out
    videos = defaultdict(set)
    for row in rows:
        videos[row["cow_id"]].add(row["source_video"])
    held_out = set()
    for cow in cows:
        cow_videos = sorted(videos[cow])
        rng.shuffle(cow_videos)
        if len(cow_videos) >= 2:
            held_out.update(cow_videos[:max(1, round(len(cow_videos) / 4))])

    # frames per part ("tr" = training, "te" = held out) and input
    data = {part: {mode: [] for mode in ("plain", "centered")} for part in ("tr", "te")}
    meta = {part: dict(y=[], l=[], w=[]) for part in ("tr", "te")}
    num_windows = 0
    for row in rows:
        features = np.load(features_dir / "train" / row["label"] / f"{row['clip']}.npy")
        if row["source_video"] in held_out:
            part = "te"
        else:
            part = "tr"
        for block in windows(features, args.stride, args.window):
            data[part]["plain"].append(block)
            data[part]["centered"].append(block - block.mean(0, keepdims=True))
            meta[part]["y"] += [cow_index[row["cow_id"]]] * len(block)
            meta[part]["l"] += [int(row["label"] == "lame")] * len(block)
            meta[part]["w"] += [num_windows] * len(block)
            num_windows += 1

    labels = {part: np.array(meta[part]["y"]) for part in meta}
    counts = np.bincount(labels["tr"], minlength=len(cows))
    result = dict(features=str(features_dir), clips=len(rows), cows=len(cows), held_out_videos=len(held_out),
                  train_frames=int(len(labels["tr"])), test_frames=int(len(labels["te"])),
                  test_cows=int(len(set(labels["te"].tolist()))), chance=round(1 / len(cows), 4),
                  majority=round(float((labels["te"] == counts.argmax()).mean()), 4))
    print(json.dumps(result), flush=True)

    for mode in ("plain", "centered"):
        x_train = np.concatenate(data["tr"][mode])
        x_test = np.concatenate(data["te"][mode])
        result[mode] = fit_eval(x_train, labels["tr"], np.array(meta["tr"]["l"]), x_test, labels["te"],
                                np.array(meta["te"]["l"]), meta["te"]["w"], len(cows), args.device, args.epochs, args.seed)
        print(mode, json.dumps(result[mode]), flush=True)
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--features", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", default="cow_id_probe.json")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    main(args)
