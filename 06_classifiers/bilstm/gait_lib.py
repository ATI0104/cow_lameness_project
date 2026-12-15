"""Shared code for the pose-track classifier (evaluation protocol fixed before any classifier was trained).

Reads the DLC keypoint archive pose_keypoints_dlc.zip in place (nothing extracted). A track is (frames, 18, [x, y, confidence]).
"""
import io
import pathlib
import zipfile

import numpy as np
import pandas as pd

NAMES = ["nose", "eye", "head", "neck", "back_front", "back_mid", "back_rear", "tail", "elbow",
         "front_left_knee", "front_left_hoof", "front_right_knee", "front_right_hoof",
         "rear_right_knee", "rear_right_hoof", "rear_thigh", "rear_left_knee", "rear_left_hoof"]
IDX = {n: i for i, n in enumerate(NAMES)}
FLIP_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 9, 10, 16, 17, 15, 13, 14]   # left <-> right partner
CONF_THR = 0.3          # fixed in advance: below this a point is treated as missing
D_FEATS = 18 * 2 + 18 + 18 * 2   # coords, confidence, velocity = 90


def open_zip(path):
    z = zipfile.ZipFile(path)
    members = {pathlib.PurePosixPath(n).stem: n for n in z.namelist() if n.endswith(".npy")}
    meta = pd.read_csv(io.BytesIO(z.read("pose_keypoints_dlc/metadata.csv")))
    return z, members, meta


def load_track(z, members, clip):
    return np.load(io.BytesIO(z.read(members[clip])))


def preprocess(trk, view):
    """Fixed rules (set in advance), none tuned on results:
    1. keypoints with confidence < 0.3 are treated as missing and linearly interpolated over time
       (a keypoint that is never confident keeps its raw values); confidence stays as an input channel
    2. coordinates are made relative to the per-frame centroid of back_front, back_mid, back_rear
       (removes cow translation and handheld camera translation)
    3. scaled by the clip's median RMS spread of all keypoints around that centroid (view independent)
    4. side-view clips are mirrored so the cow always faces right (nose right of tail), left/right swapped
    Returns feats (T, 90) float32 and rel coords (T, 18, 2).
    """
    xy = trk[:, :, :2].astype(np.float64).copy()
    conf = np.clip(trk[:, :, 2].astype(np.float64), 0, 1)
    T = len(xy)
    t = np.arange(T)
    bad = conf < CONF_THR
    for k in range(18):
        good = ~bad[:, k]
        if good.sum() >= 2 and bad[:, k].any():
            for c in range(2):
                xy[bad[:, k], k, c] = np.interp(t[bad[:, k]], t[good], xy[good, k, c])
        elif good.sum() == 1:
            xy[:, k, :] = xy[good][0, k, :]
    spine = [IDX["back_front"], IDX["back_mid"], IDX["back_rear"]]
    cen = xy[:, spine, :].mean(1)
    rel = xy - cen[:, None, :]
    scale = float(np.median(np.sqrt((rel ** 2).sum(-1).mean(-1))))
    rel = rel / (scale if scale > 1e-6 else 1.0)
    if view == "side" and np.mean(rel[:, IDX["nose"], 0] - rel[:, IDX["tail"], 0]) < 0:
        rel[:, :, 0] *= -1
        rel, conf = rel[:, FLIP_IDX], conf[:, FLIP_IDX]
    coords = rel.reshape(T, -1)
    vel = np.vstack([np.zeros((1, coords.shape[1])), np.diff(coords, axis=0)])
    return np.hstack([coords, conf, vel]).astype(np.float32), rel


def stride_lag(rel, lo=10, hi=60, min_peak=0.1):
    """First autocorrelation peak (frames) of the 3 main motion components of one clip; None if no clear peak."""
    T = len(rel)
    X = rel.reshape(T, -1)
    X = X - X.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    acs = []
    for j in range(min(3, len(S))):
        s = U[:, j] * S[j]
        s = s - s.mean()
        ac = np.correlate(s, s, "full")[T - 1:T - 1 + hi + 2]
        if ac[0] <= 0:
            continue
        lags_ = np.arange(len(ac))
        acs.append((ac * T / (T - lags_)) / ac[0])   # unbiased estimator: does not shrink or shift late peaks
    if not acs:
        return None, 0.0
    ac = np.mean(acs, 0)
    for lag in range(lo, min(hi, T // 2)):
        if ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1] and ac[lag] > min_peak:
            return lag, float(ac[lag])
    return None, 0.0


def window_from_lags(lags, n_strides=4, lo=40, hi=200):
    """Pre-registered rule: window = 4 median stride periods, rounded to the nearest 10 frames, kept in [40, 200]."""
    return int(np.clip(round(n_strides * float(np.median(lags)) / 10) * 10, lo, hi))


def train_stride_window(z, members, meta, seed=0, max_clips=400):
    """Stride statistics from TRAIN-split static side-view clips of >= 120 frames only."""
    m = meta[(meta["split"] == "train") & (meta["camera"] == "static") & (meta["view"] == "side")
             & (meta["frames"] >= 120)]
    m = m.sample(min(len(m), max_clips), random_state=seed)
    rows = []
    for r in m.itertuples():
        _, rel = preprocess(load_track(z, members, r.clip), r.view)
        lag, h = stride_lag(rel)
        rows.append({"clip": r.clip, "label": r.label, "cow_id": r.cow_id, "lag": lag, "peak": h})
    return pd.DataFrame(rows)
