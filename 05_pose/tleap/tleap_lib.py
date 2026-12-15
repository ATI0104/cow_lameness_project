"""Shared code for static / temporal T-LEAP pose training on the cow dataset.

Only the T-LEAP *network* is taken from the Russello et al. repo (Apache-2.0).
Data loading, loss masking and evaluation are our own, following the evaluation protocol summarised in README.md ("Protocol rules"),
which was fixed on 19 Nov 2026, before any run.
"""
import importlib.util
import math
import pathlib

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

NAMES = ["nose", "eye", "head", "neck", "back_front", "back_mid", "back_rear", "tail",
         "elbow", "front_left_knee", "front_left_hoof", "front_right_knee",
         "front_right_hoof", "rear_right_knee", "rear_right_hoof", "rear_thigh",
         "rear_left_knee", "rear_left_hoof"]
K = len(NAMES)  # 18
DROP_STEMS = {"62938", "frame_078"}  # two training images that contain 2 labelled cows
PAD_VALUE = 114
# Left/right partner of each keypoint, taken from the group's data.yaml (flip_idx).
FLIP_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 9, 10, 16, 17, 15, 13, 14]


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def load_tleap_class(repo_dir):
    """Import TLEAP straight from the repo file, so no package-name clashes."""
    path = pathlib.Path(repo_dir) / "models" / "tleap.py"
    spec = importlib.util.spec_from_file_location("tleap_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TLEAP


# ----------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------
def _index(root, sub, exts):
    out = {}
    for p in (pathlib.Path(root) / sub).rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            if p.stem in out:
                raise RuntimeError(f"duplicate file stem {p.stem} in {sub}")
            out[p.stem] = p
    return out


def make_records(root, meta_df):
    imgs = _index(root, "images", {".jpg", ".jpeg", ".png"})
    labs = _index(root, "labels", {".txt"})
    records = []
    for row in meta_df.to_dict("records"):
        stem = pathlib.Path(row["file"]).stem
        row["stem"] = stem
        row["img"] = imgs[stem]
        row["lab"] = labs[stem]
        records.append(row)
    return records


def build_splits(train_root, test_root):
    """Returns dict of record lists: train, val_sel, val_other.

    val_sel   = validation images from cows NOT in the held-out set (used to pick the epoch)
    val_other = validation images from cows that also appear in the held-out set (logged only)
    The held-out images themselves are never loaded here, only its cow ids are read.
    """
    meta = pd.read_csv(pathlib.Path(train_root) / "metadata.csv")
    held_cows = set(pd.read_csv(pathlib.Path(test_root) / "metadata.csv")["cow_id"].dropna())

    stems = meta["file"].map(lambda f: pathlib.Path(f).stem)
    train = meta[(meta["split"] == "train") & ~stems.isin(DROP_STEMS)]
    val = meta[meta["split"] == "val"]

    tr_cows, va_cows = set(train["cow_id"].dropna()), set(val["cow_id"].dropna())
    assert not (tr_cows & va_cows), "train and val share cows"
    assert not (tr_cows & held_cows), "train and held-out share cows"

    val_sel = val[~val["cow_id"].isin(held_cows)]
    val_other = val[val["cow_id"].isin(held_cows)]
    return {
        "train": make_records(train_root, train),
        "val_sel": make_records(train_root, val_sel),
        "val_other": make_records(train_root, val_other),
    }


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
def letterbox(img, size):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.full((size, size, 3), PAD_VALUE, np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, s


def crop_square(img, cx, cy, side):
    """Square window of the given side centred on (cx, cy); outside the frame is padded."""
    S = max(8, int(round(side)))
    x0, y0 = int(round(cx - S / 2)), int(round(cy - S / 2))
    H, W = img.shape[:2]
    canvas = np.full((S, S, 3), PAD_VALUE, np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + S), min(H, y0 + S)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return canvas, x0, y0, S


def augment(img, xy, rng):
    """Rotation +-10 degrees and brightness/contrast, as in the T-LEAP paper."""
    size = img.shape[0]
    angle = rng.uniform(-10, 10)
    M = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (size, size), borderValue=(PAD_VALUE,) * 3)
    xy = xy @ M[:, :2].T + M[:, 2]
    alpha, beta = rng.uniform(0.75, 1.25), rng.uniform(-25, 25)
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return img, xy


class CowPoseDataset(Dataset):
    def __init__(self, records, size=256, sigma=6.0, train=False, seed=0, flip=False,
                 crop=False, margin=1.25):
        self.records, self.size, self.sigma, self.train = records, size, sigma, train
        self.flip, self.crop, self.margin = flip, crop, margin
        self.rng = np.random.default_rng(seed)
        self.yy, self.xx = np.mgrid[0:size, 0:size].astype(np.float32)

    def __len__(self):
        return len(self.records)

    def _heatmaps(self, xy, mask):
        heat = np.zeros((K, self.size, self.size), np.float32)
        for k in range(K):
            if mask[k]:
                d2 = (self.xx - xy[k, 0]) ** 2 + (self.yy - xy[k, 1]) ** 2
                heat[k] = np.exp(-d2 / (2 * self.sigma ** 2))
        return heat

    def __getitem__(self, i):
        r = self.records[i]
        img = cv2.imread(str(r["img"]), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"cannot read {r['img']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]

        lines = [l for l in pathlib.Path(r["lab"]).read_text().splitlines() if l.strip()]
        assert len(lines) == 1, f"{r['lab']} has {len(lines)} label lines, expected 1"
        arr = np.array(lines[0].split(), dtype=np.float64)
        assert arr.size == 5 + 3 * K, f"{r['lab']}: {arr.size} values"
        diag = math.hypot(arr[3] * W, arr[4] * H)
        kp = arr[5:].reshape(K, 3)
        xy_orig = kp[:, :2] * np.array([W, H])
        vis = kp[:, 2] > 0

        origin = np.zeros(2)
        if self.crop:
            # Top-down: square window around the labelled cow box (side = longer box side * margin).
            # Training adds random scale/shift so the model tolerates imperfect boxes.
            cx, cy, side = arr[1] * W, arr[2] * H, max(arr[3] * W, arr[4] * H) * self.margin
            if self.train:
                side *= self.rng.uniform(0.9, 1.15)
                cx += self.rng.uniform(-0.08, 0.08) * side
                cy += self.rng.uniform(-0.08, 0.08) * side
            window, x0, y0, S = crop_square(img, cx, cy, side)
            interp = cv2.INTER_AREA if S > self.size else cv2.INTER_LINEAR
            canvas = cv2.resize(window, (self.size, self.size), interpolation=interp)
            s = self.size / S
            origin = np.array([x0, y0], dtype=np.float64)
            xy = (xy_orig - origin) * s
        else:
            canvas, s = letterbox(img, self.size)
            xy = xy_orig * s
        if self.train and self.flip and self.rng.random() < 0.5:
            # Mirror the picture and swap left/right labels, so "left hoof" always means the
            # cow's own left hoof. x' = (size - 1) - x because heatmap pixels sit on integers.
            canvas = np.ascontiguousarray(canvas[:, ::-1])
            xy = xy.copy()
            xy[:, 0] = (self.size - 1) - xy[:, 0]
            xy, vis = xy[FLIP_IDX], vis[FLIP_IDX]
        if self.train:
            canvas, xy = augment(canvas, xy, self.rng)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < self.size) & (xy[:, 1] >= 0) & (xy[:, 1] < self.size)
        mask = vis & inside

        return {
            "image": torch.from_numpy(canvas.astype(np.float32) / 255.0).permute(2, 0, 1),
            "heat": torch.from_numpy(self._heatmaps(xy, mask)),
            "mask": torch.from_numpy(mask.astype(np.float32)),
            "xy": torch.from_numpy(xy.astype(np.float32)),            # network-input coordinates
            "xy_orig": torch.from_numpy(xy_orig.astype(np.float32)),  # original image pixels
            "vis": torch.from_numpy(vis.astype(np.float32)),
            "scale": torch.tensor(s, dtype=torch.float32),
            "origin": torch.from_numpy(origin.astype(np.float32)),   # crop top-left in original pixels
            "diag": torch.tensor(diag, dtype=torch.float32),
            "idx": i,
        }


def save_check_image(ds, path, n=6):
    """Draws the keypoints on the exact tensors the network sees. Look at it before training."""
    if len(ds) == 0:
        return
    tiles = []
    for i in range(min(n, len(ds))):
        b = ds[i]
        img = (b["image"].permute(1, 2, 0).numpy() * 255).astype(np.uint8).copy()
        for k in range(K):
            if b["mask"][k] > 0:
                x, y = int(b["xy"][k, 0]), int(b["xy"][k, 1])
                cv2.circle(img, (x, y), 4, (255, 0, 0), -1)
                cv2.putText(img, str(k), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        tiles.append(img)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[j:j + 3]) for j in range(0, len(tiles), 3)]
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def crop_coverage(ds):
    """Share of labelled keypoints that fall inside the network input (no augmentation)."""
    inside = total = 0
    for i in range(len(ds)):
        b = ds[i]
        inside += int(b["mask"].sum().item())
        total += int(b["vis"].sum().item())
    return inside / max(total, 1)


# ----------------------------------------------------------------------------
# Evaluation (protocol of 19 Nov 2026)
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict(model, ds, device, batch_size=8):
    """One row per scored keypoint (visibility > 0): file, view, kp, dist_px, norm."""
    model.eval()
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
    rows = []
    for b in loader:
        out = model(b["image"].to(device)).float().cpu()          # [B, K, S, S]
        flat = out.flatten(2).argmax(-1)
        py, px = (flat // ds.size).float(), (flat % ds.size).float()
        pred = torch.stack([px, py], -1) / b["scale"].view(-1, 1, 1) + b["origin"].view(-1, 1, 2)
        dist = (pred - b["xy_orig"]).norm(dim=-1)                   # [B, K]
        for j, idx in enumerate(b["idx"].tolist()):
            rec = ds.records[idx]
            for k in range(K):
                if b["vis"][j, k] > 0:
                    d = dist[j, k].item()
                    rows.append({"file": rec["file"], "view": rec.get("view"), "kp": NAMES[k],
                                 "dist_px": d, "norm": d / b["diag"][j].item()})
    return pd.DataFrame(rows, columns=["file", "view", "kp", "dist_px", "norm"])


def summarize(df):
    if len(df) == 0:
        return {"n": 0, "px": float("nan"), "norm": float("nan"),
                "pck05": float("nan"), "pck10": float("nan")}
    return {"n": int(len(df)), "px": float(df["dist_px"].mean()), "norm": float(df["norm"].mean()),
            "pck05": float((df["norm"] <= 0.05).mean()), "pck10": float((df["norm"] <= 0.10).mean())}
