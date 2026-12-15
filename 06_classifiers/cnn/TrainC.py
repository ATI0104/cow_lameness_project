import os

# Avoid OpenMP library clashes (torch + sklearn) that crash with a segfault
# on macOS / Anaconda. Must be set before numpy / torch are imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. SETTINGS
# ============================================================

DATA_DIR = "/Users/esrakanat/Desktop/pose_keypoints_dlc"
MODEL_PREFIX = os.path.join(DATA_DIR, "best_cnn_bigru_gait_v2")

RAW_CHANNELS = 90          # 18 keypoints x (x, y, conf, dx, dy)
GAIT_CHANNELS = 12
INPUT_CHANNELS = RAW_CHANNELS + GAIT_CHANNELS

SEQUENCE_LENGTH = 128      # window length given to the network
KEEP_NATIVE_TIME = True    # True: crop windows, False: resample whole clip to 128
EVAL_STRIDE = 64           # window stride at evaluation time

SMOOTH_WINDOW = 5          # odd number, moving-average smoothing of keypoints
CONFIDENCE_THRESHOLD = 0.3

BATCH_SIZE = 32
MAX_EPOCHS = 60
PATIENCE = 15
N_SEEDS = 3                # ensemble size (set 1 for a quick run)

LEARNING_RATE = 0.002      # peak LR of OneCycle
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.1

CONV_CHANNELS = 64
GRU_HIDDEN = 48
INPUT_DROPOUT = 0.1
NOISE_STD = 0.05

RUN_BASELINE = True        # gradient-boosting baseline (needs scikit-learn)

LABELS = {"control": 0, "lame": 1}
CLASS_NAMES = ["control", "lame"]

BASE_SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed(BASE_SEED)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("Using device:", DEVICE)


# ============================================================
# 2. FEATURE HELPERS
# ============================================================

def calculate_distance(a, b):
    return np.linalg.norm(a - b, axis=-1)


def calculate_angle(a, b, c):
    """Angle ABC in radians."""
    ba = a - b
    bc = c - b
    dot = np.sum(ba * bc, axis=-1)
    denominator = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    cosine = np.zeros_like(dot)
    valid = denominator > 1e-8
    cosine[valid] = dot[valid] / denominator[valid]
    return np.arccos(np.clip(cosine, -1.0, 1.0))


def resample_features(features, length):
    old_positions = np.linspace(0, 1, len(features))
    new_positions = np.linspace(0, 1, length)
    result = np.zeros((length, features.shape[1]), dtype=np.float32)
    for channel in range(features.shape[1]):
        result[:, channel] = np.interp(
            new_positions, old_positions, features[:, channel]
        )
    return result


def interpolate_low_confidence(xy, conf, threshold):
    """Replace low-confidence keypoint positions by linear interpolation."""
    T, K, _ = xy.shape
    out = xy.copy()
    t = np.arange(T)
    for k in range(K):
        good = conf[:, k] >= threshold
        if good.all() or good.sum() < 2:
            continue
        for d in range(2):
            out[:, k, d] = np.interp(t, t[good], xy[good, k, d])
    return out


def smooth_time(x, window):
    """Moving average over axis 0 (window must be odd)."""
    if window <= 1 or len(x) < window:
        return x
    pad = window // 2
    kernel = np.ones(window) / window
    pad_width = [(pad, pad)] + [(0, 0)] * (x.ndim - 1)
    xp = np.pad(x, pad_width, mode="edge")
    flat = xp.reshape(len(xp), -1)
    out = np.stack(
        [np.convolve(flat[:, i], kernel, mode="valid") for i in range(flat.shape[1])],
        axis=1,
    )
    return out.reshape(x.shape).astype(x.dtype)


# ============================================================
# 3. KEYPOINTS -> FEATURES  (returns array of shape (T, 102))
# ============================================================

def prepare_keypoints(data):

    data = np.asarray(data, dtype=np.float32)

    if data.ndim != 3 or data.shape[1:] != (18, 3):
        raise ValueError(f"Unexpected keypoint shape: {data.shape}")

    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    T = len(data)

    xy = data[:, :, :2].copy()
    confidence = np.clip(data[:, :, 2], 0, 1)

    # clean + smooth trajectories
    xy = interpolate_low_confidence(xy, confidence, CONFIDENCE_THRESHOLD)
    xy = smooth_time(xy, SMOOTH_WINDOW)

    # body normalisation (one robust body length for the whole clip)
    body_front = xy[:, 4]
    body_rear = xy[:, 6]
    body_center = (body_front + body_rear) / 2.0
    lengths = calculate_distance(body_front, body_rear)
    valid_lengths = lengths[lengths > 1]
    body_length = float(np.median(valid_lengths)) if len(valid_lengths) else 1.0

    nxy = (xy - body_center[:, None, :]) / body_length

    # raw movement
    delta = np.zeros_like(nxy)
    if T > 1:
        delta[1:] = nxy[1:] - nxy[:-1]

    raw = np.concatenate([nxy, confidence[:, :, None], delta], axis=2)
    raw = raw.reshape(T, RAW_CHANNELS)

    # gait features
    body_speed = np.zeros(T)
    body_vertical = np.zeros(T)
    if T > 1:
        body_speed[1:] = (
            np.linalg.norm(body_center[1:] - body_center[:-1], axis=1) / body_length
        )
        body_vertical[1:] = np.abs(nxy[1:, 5, 1] - nxy[:-1, 5, 1])

    hoof_indices = {"fl": 10, "fr": 12, "rr": 14, "rl": 17}
    hoof = {}
    for name, idx in hoof_indices.items():
        speed = np.zeros(T)
        if T > 1:
            speed[1:] = np.linalg.norm(nxy[1:, idx] - nxy[:-1, idx], axis=1)
        hoof[name] = speed

    front_asym = np.abs(hoof["fl"] - hoof["fr"])
    rear_asym = np.abs(hoof["rl"] - hoof["rr"])

    knees = [(8, 9, 10), (8, 11, 12), (15, 13, 14), (15, 16, 17)]
    angles = [
        calculate_angle(nxy[:, a], nxy[:, b], nxy[:, c]) / np.pi
        for a, b, c in knees
    ]

    gait = np.column_stack([
        body_speed, body_vertical,
        hoof["fl"], hoof["fr"], hoof["rl"], hoof["rr"],
        front_asym, rear_asym,
        angles[0], angles[1], angles[2], angles[3],
    ])

    return np.concatenate([raw, gait], axis=1).astype(np.float32)


# ============================================================
# 4. LOAD DATA (features are computed once and kept in memory)
# ============================================================

def load_split(split):
    clips = []
    split_dir = os.path.join(DATA_DIR, split)

    for class_name, label in LABELS.items():
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(class_dir)

        for filename in sorted(os.listdir(class_dir)):
            if not filename.endswith(".npy"):
                continue
            feats = prepare_keypoints(np.load(os.path.join(class_dir, filename)))
            if not KEEP_NATIVE_TIME:
                feats = resample_features(feats, SEQUENCE_LENGTH)
            clips.append((feats, label))

    if not clips:
        raise RuntimeError(f"No files found in {split_dir}")

    lengths = np.array([len(f) for f, _ in clips])
    print(
        f"{split}: {len(clips)} clips | frames per clip "
        f"min/median/max = {lengths.min()}/{int(np.median(lengths))}/{lengths.max()}"
    )
    return clips


def normalise_clips(clips, mean, std):
    out = []
    for feats, label in clips:
        x = np.clip((feats - mean) / std, -10, 10).astype(np.float32)
        out.append((x, label))
    return out


# ============================================================
# 5. DATASETS
# ============================================================

def pad_to_length(x, length):
    if len(x) >= length:
        return x
    return np.pad(x, ((0, length - len(x)), (0, 0)), mode="wrap")


def time_stretch(x, factor):
    T = len(x)
    new_T = max(2, int(round(T * factor)))
    pos = np.linspace(0, T - 1, new_T)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    frac = (pos - lo)[:, None]
    return (x[lo] * (1 - frac) + x[hi] * frac).astype(np.float32)


class TrainDataset(Dataset):
    """Random crop + augmentation."""

    def __init__(self, clips):
        self.clips = clips

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        x, label = self.clips[index]

        if KEEP_NATIVE_TIME and random.random() < 0.5:
            x = time_stretch(x, random.uniform(0.8, 1.2))

        x = pad_to_length(x, SEQUENCE_LENGTH)
        start = random.randint(0, len(x) - SEQUENCE_LENGTH)
        w = x[start:start + SEQUENCE_LENGTH].copy()

        w *= np.random.uniform(0.9, 1.1, size=(1, w.shape[1])).astype(np.float32)
        w += np.random.normal(0, NOISE_STD, size=w.shape).astype(np.float32)

        if random.random() < 0.5:
            length = random.randint(4, 16)
            s = random.randint(0, SEQUENCE_LENGTH - length)
            w[s:s + length] = 0.0

        return (
            torch.from_numpy(np.ascontiguousarray(w.T)).float(),
            torch.tensor(label, dtype=torch.long),
        )


class EvalDataset(Dataset):
    """Sliding windows; predictions are averaged per clip later."""

    def __init__(self, clips):
        self.arrays = []
        self.items = []

        for ci, (x, _) in enumerate(clips):
            x = pad_to_length(x, SEQUENCE_LENGTH)
            self.arrays.append(x)
            last = len(x) - SEQUENCE_LENGTH
            starts = list(range(0, last + 1, EVAL_STRIDE))
            if starts[-1] != last:
                starts.append(last)
            for s in starts:
                self.items.append((ci, s))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        ci, s = self.items[index]
        w = self.arrays[ci][s:s + SEQUENCE_LENGTH]
        return torch.from_numpy(np.ascontiguousarray(w.T)).float(), ci


# ============================================================
# 6. MODEL
# ============================================================

class ResidualBlock(nn.Module):

    def __init__(self, channels, dilation, dropout=0.25):
        super().__init__()
        padding = 2 * dilation
        self.conv1 = nn.Conv1d(channels, channels, 5, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 5, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        return F.gelu(out + x)


class CNNBiGRUAttention(nn.Module):

    def __init__(self):
        super().__init__()

        channel_dropout = getattr(nn, "Dropout1d", nn.Dropout)
        self.input_dropout = channel_dropout(INPUT_DROPOUT)

        self.input_conv = nn.Sequential(
            nn.Conv1d(INPUT_CHANNELS, CONV_CHANNELS, 7, padding=3),
            nn.BatchNorm1d(CONV_CHANNELS),
            nn.GELU(),
        )

        self.residual_blocks = nn.Sequential(
            ResidualBlock(CONV_CHANNELS, 1),
            ResidualBlock(CONV_CHANNELS, 2),
            ResidualBlock(CONV_CHANNELS, 4),
        )

        self.bigru = nn.GRU(
            input_size=CONV_CHANNELS,
            hidden_size=GRU_HIDDEN,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        d = 2 * GRU_HIDDEN
        self.attention = nn.Sequential(
            nn.Linear(d, GRU_HIDDEN), nn.Tanh(), nn.Linear(GRU_HIDDEN, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(2 * d, 64),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.input_dropout(x)
        x = self.input_conv(x)
        x = self.residual_blocks(x)
        x = x.transpose(1, 2)
        x, _ = self.bigru(x)

        weights = torch.softmax(self.attention(x), dim=1)
        attended = torch.sum(x * weights, dim=1)
        average = torch.mean(x, dim=1)

        return self.classifier(torch.cat([attended, average], dim=1))


# ============================================================
# 7. METRICS / PREDICTION
# ============================================================

def calculate_metrics(y_true, y_pred):
    cm = np.zeros((2, 2), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        cm[int(actual), int(predicted)] += 1

    control_recall = cm[0, 0] / max(cm[0].sum(), 1)
    lame_recall = cm[1, 1] / max(cm[1].sum(), 1)
    accuracy = np.trace(cm) / max(cm.sum(), 1)

    f1_scores = []
    for c in range(2):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1_scores.append(2 * precision * recall / max(precision + recall, 1e-8))

    return {
        "accuracy": accuracy,
        "balanced_accuracy": (control_recall + lame_recall) / 2,
        "macro_f1": float(np.mean(f1_scores)),
        "control_recall": control_recall,
        "lame_recall": lame_recall,
        "confusion_matrix": cm,
    }


@torch.no_grad()
def predict_probs(model, clips):
    """Clip-level probabilities (average over sliding windows)."""
    model.eval()
    dataset = EvalDataset(clips)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    probs = np.zeros((len(clips), 2))
    counts = np.zeros(len(clips))

    for x, ci in loader:
        p = torch.softmax(model(x.to(DEVICE)), dim=1).cpu().numpy()
        for row, c in zip(p, ci.numpy()):
            probs[c] += row
            counts[c] += 1

    return probs / counts[:, None]


def evaluate_probs(probs, labels):
    labels = np.asarray(labels)
    metrics = calculate_metrics(labels, probs.argmax(axis=1))
    metrics["loss"] = float(
        -np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-8, 1)))
    )
    return metrics


def print_metrics(title, m):
    print(f"\n----- {title} -----")
    print(f"Accuracy: {m['accuracy']:.4f} | Balanced acc: {m['balanced_accuracy']:.4f} "
          f"| Macro F1: {m['macro_f1']:.4f}")
    print(f"Control recall: {m['control_recall']:.4f} | Lame recall: {m['lame_recall']:.4f}")
    print("Confusion matrix (rows = true, cols = predicted):")
    print(m["confusion_matrix"])


# ============================================================
# 8. TRAINING ONE MODEL
# ============================================================

def train_one(seed, train_clips, val_clips, class_weights):

    set_seed(seed)

    model = CNNBiGRUAttention().to(DEVICE)

    train_loader = DataLoader(
        TrainDataset(train_clips),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=LABEL_SMOOTHING
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        epochs=MAX_EPOCHS,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )

    val_labels = [l for _, l in val_clips]

    best_score, best_loss = -1.0, float("inf")
    best_state, best_epoch = None, 0
    bad_epochs = 0

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()
        total_loss, correct, seen = 0.0, 0, 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)

        val = evaluate_probs(predict_probs(model, val_clips), val_labels)

        print(
            f"[seed {seed}] Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"train loss {total_loss / seen:.4f} acc {correct / seen:.4f} | "
            f"val loss {val['loss']:.4f} acc {val['accuracy']:.4f} "
            f"bal {val['balanced_accuracy']:.4f} "
            f"(ctrl {val['control_recall']:.2f} / lame {val['lame_recall']:.2f})"
        )

        score = val["balanced_accuracy"]
        improved = score > best_score + 1e-6
        tie_better_loss = abs(score - best_score) <= 1e-6 and val["loss"] < best_loss

        if improved or tie_better_loss:
            best_score, best_loss, best_epoch = score, val["loss"], epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"[seed {seed}] Early stopping.")
                break

    model.load_state_dict(best_state)
    print(f"[seed {seed}] Best epoch {best_epoch}, val balanced acc {best_score:.4f}")
    return model, best_state, best_epoch, best_score


# ============================================================
# 9. OPTIONAL BASELINE (clip-level statistics + gradient boosting)
# ============================================================

def clip_statistics(feats):
    gait = feats[:, RAW_CHANNELS:]
    raw = feats[:, :RAW_CHANNELS].reshape(len(feats), 18, 5)

    parts = [
        gait.mean(0), gait.std(0),
        np.percentile(gait, 10, axis=0),
        np.percentile(gait, 50, axis=0),
        np.percentile(gait, 90, axis=0),
        raw[:, :, :2].std(0).ravel(),                 # range of motion per keypoint
        np.abs(raw[:, :, 3:5]).mean(0).ravel(),       # mean speed per keypoint
        [np.log(len(feats))],
    ]
    return np.concatenate([np.ravel(p) for p in parts])


def run_baseline(train_raw, val_raw, test_raw):
    try:
        # GradientBoostingClassifier does not use OpenMP (no segfault with torch)
        from sklearn.ensemble import GradientBoostingClassifier
    except ImportError:
        print("scikit-learn not available, skipping baseline.")
        return

    def to_xy(clips):
        X = np.stack([clip_statistics(f) for f, _ in clips])
        y = np.array([l for _, l in clips])
        return X, y

    Xtr, ytr = to_xy(train_raw)
    Xva, yva = to_xy(val_raw)
    Xte, yte = to_xy(test_raw)

    clf = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, random_state=BASE_SEED,
    ).fit(Xtr, ytr)

    for name, X, y in [("val", Xva, yva), ("test", Xte, yte)]:
        m = calculate_metrics(y, clf.predict(X))
        print(f"Baseline {name}: acc {m['accuracy']:.4f} | "
              f"balanced acc {m['balanced_accuracy']:.4f}")


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("\nLoading clips and computing features (one time)...")
    train_raw = load_split("train")
    val_raw = load_split("val")
    test_raw = load_split("test")

    if RUN_BASELINE:
        print("\nBaseline (gradient boosting on clip statistics):")
        run_baseline(train_raw, val_raw, test_raw)

    # normalisation from training data only
    cat = np.concatenate([f for f, _ in train_raw], axis=0)
    mean = cat.mean(axis=0)
    std = cat.std(axis=0)
    std[std < 1e-6] = 1.0

    train_clips = normalise_clips(train_raw, mean, std)
    val_clips = normalise_clips(val_raw, mean, std)
    test_clips = normalise_clips(test_raw, mean, std)

    train_labels = np.array([l for _, l in train_clips])
    val_labels = np.array([l for _, l in val_clips])
    test_labels = np.array([l for _, l in test_clips])

    class_counts = np.bincount(train_labels, minlength=2)
    class_weights = torch.tensor(
        len(train_labels) / (2.0 * class_counts),
        dtype=torch.float32, device=DEVICE,
    )
    print("\nClass counts:", class_counts)

    models = []
    for i in range(N_SEEDS):
        seed = BASE_SEED + i
        print(f"\n===== Training model {i + 1}/{N_SEEDS} (seed {seed}) =====")
        model, state, epoch, score = train_one(seed, train_clips, val_clips, class_weights)
        torch.save(
            {
                "model_state": state, "mean": mean, "std": std,
                "epoch": epoch, "val_balanced_accuracy": score,
                "sequence_length": SEQUENCE_LENGTH,
                "keep_native_time": KEEP_NATIVE_TIME,
            },
            f"{MODEL_PREFIX}_seed{seed}.pth",
        )
        models.append(model)

    # evaluation (test set is only looked at here, never used for selection)
    val_probs_all = [predict_probs(m, val_clips) for m in models]
    test_probs_all = [predict_probs(m, test_clips) for m in models]

    for i, tp in enumerate(test_probs_all):
        m = evaluate_probs(tp, test_labels)
        print(f"Single model {i + 1}: test acc {m['accuracy']:.4f} | "
              f"balanced acc {m['balanced_accuracy']:.4f}")

    val_metrics = evaluate_probs(np.mean(val_probs_all, axis=0), val_labels)
    test_metrics = evaluate_probs(np.mean(test_probs_all, axis=0), test_labels)

    print_metrics(f"ENSEMBLE of {N_SEEDS} - VALIDATION", val_metrics)
    print_metrics(f"ENSEMBLE of {N_SEEDS} - FINAL TEST", test_metrics)
    print("\nClass order:", CLASS_NAMES)
    print("Training completed!")


if __name__ == "__main__":
    main()