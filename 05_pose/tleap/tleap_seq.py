"""Temporal (sequence) version of the cow pose dataset for T-LEAP, seq_length > 1.

Each sample is `seq` frames ending at the labelled frame: [t - (seq-1)*stride, ..., t - stride, t].
All frames get exactly the same crop window, flip, rotation and brightness, so motion between
frames is real motion. The label belongs to the last frame only. Images without earlier frames
(phone photos, unmatched images) repeat the labelled frame (zero motion) and are counted at start-up.
"""
import math
import pathlib

import cv2
import numpy as np
import torch

import tleap_lib as T


def attach_sequences(records, cache, seq, stride):
    """Adds r["prev"]: earlier frames' paths (oldest first, None = missing). Returns (real, repeated)."""
    cache = pathlib.Path(cache)
    real = rep = 0
    for r in records:
        prev = []
        for j in range(seq - 1, 0, -1):
            p = cache / f"{r['stem']}_s{stride}_p{j}.jpg"
            prev.append(p if p.exists() else None)
        r["prev"] = prev
        if all(p is not None for p in prev):
            real += 1
        else:
            rep += 1
    return real, rep


def _read(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def augment_seq(frames, xy, rng):
    """Same draw order as tleap_lib.augment, one set of parameters applied to every frame."""
    size = frames[0].shape[0]
    angle = rng.uniform(-10, 10)
    M = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
    alpha, beta = rng.uniform(0.75, 1.25), rng.uniform(-25, 25)
    out = []
    for f in frames:
        f = cv2.warpAffine(f, M, (size, size), borderValue=(T.PAD_VALUE,) * 3)
        out.append(np.clip(f.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8))
    return out, xy @ M[:, :2].T + M[:, 2]


class CowSeqDataset(T.CowPoseDataset):
    def __init__(self, records, seq, size=256, sigma=6.0, train=False, seed=0, flip=False,
                 crop=True, margin=1.25):
        super().__init__(records, size, sigma, train, seed, flip, crop, margin)
        self.seq = seq

    def __getitem__(self, i):
        r = self.records[i]
        cur = _read(r["img"])
        H, W = cur.shape[:2]
        prev = [cur if p is None else _read(p) for p in r["prev"]]
        for f in prev:
            assert f.shape == cur.shape, f"frame size mismatch for {r['img']}: {f.shape} vs {cur.shape}"
        frames = prev + [cur]
        assert len(frames) == self.seq

        lines = [l for l in pathlib.Path(r["lab"]).read_text().splitlines() if l.strip()]
        assert len(lines) == 1, f"{r['lab']} has {len(lines)} label lines, expected 1"
        arr = np.array(lines[0].split(), dtype=np.float64)
        assert arr.size == 5 + 3 * T.K, f"{r['lab']}: {arr.size} values"
        diag = math.hypot(arr[3] * W, arr[4] * H)
        kp = arr[5:].reshape(T.K, 3)
        xy_orig = kp[:, :2] * np.array([W, H])
        vis = kp[:, 2] > 0

        origin = np.zeros(2)
        if self.crop:
            cx, cy, side = arr[1] * W, arr[2] * H, max(arr[3] * W, arr[4] * H) * self.margin
            if self.train:
                side *= self.rng.uniform(0.9, 1.15)
                cx += self.rng.uniform(-0.08, 0.08) * side
                cy += self.rng.uniform(-0.08, 0.08) * side
            canv, S = [], None
            for f in frames:
                window, x0, y0, S = T.crop_square(f, cx, cy, side)
                interp = cv2.INTER_AREA if S > self.size else cv2.INTER_LINEAR
                canv.append(cv2.resize(window, (self.size, self.size), interpolation=interp))
            s = self.size / S
            origin = np.array([x0, y0], dtype=np.float64)
            xy = (xy_orig - origin) * s
        else:
            canv, s = [], None
            for f in frames:
                c, s = T.letterbox(f, self.size)
                canv.append(c)
            xy = xy_orig * s
        if self.train and self.flip and self.rng.random() < 0.5:
            canv = [np.ascontiguousarray(c[:, ::-1]) for c in canv]
            xy = xy.copy()
            xy[:, 0] = (self.size - 1) - xy[:, 0]
            xy, vis = xy[T.FLIP_IDX], vis[T.FLIP_IDX]
        if self.train:
            canv, xy = augment_seq(canv, xy, self.rng)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < self.size) & (xy[:, 1] >= 0) & (xy[:, 1] < self.size)
        mask = vis & inside

        stack = np.stack(canv).astype(np.float32) / 255.0          # [seq, H, W, 3]
        return {
            "image": torch.from_numpy(stack).permute(0, 3, 1, 2).contiguous(),   # [seq, 3, H, W]
            "heat": torch.from_numpy(self._heatmaps(xy, mask)),
            "mask": torch.from_numpy(mask.astype(np.float32)),
            "xy": torch.from_numpy(xy.astype(np.float32)),
            "xy_orig": torch.from_numpy(xy_orig.astype(np.float32)),
            "vis": torch.from_numpy(vis.astype(np.float32)),
            "scale": torch.tensor(s, dtype=torch.float32),
            "origin": torch.from_numpy(origin.astype(np.float32)),
            "diag": torch.tensor(diag, dtype=torch.float32),
            "idx": i,
        }


def save_seq_check_image(ds, path, n=3):
    """Rows = samples, columns = frames oldest to newest; keypoints drawn on the LAST frame only."""
    if len(ds) == 0:
        return
    rows = []
    for i in range(min(n, len(ds))):
        b = ds[i]
        tiles = []
        for t in range(b["image"].shape[0]):
            img = (b["image"][t].permute(1, 2, 0).numpy() * 255).astype(np.uint8).copy()
            if t == b["image"].shape[0] - 1:
                for k in range(T.K):
                    if b["mask"][k] > 0:
                        x, y = int(b["xy"][k, 0]), int(b["xy"][k, 1])
                        cv2.circle(img, (x, y), 4, (255, 0, 0), -1)
                        cv2.putText(img, str(k), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            tiles.append(img)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
