"""
Numbers of the main DINO model (center_delta + per-frame video adversary, cd_advframe_video01) for the report.

    python cdadv_numbers.py   (from the project folder) -> printout and logs/thesis_cdadv/roc_cdadv.txt

    main table  test metrics of the main model (clip, video, cow and subgroups), correct lame / control clips
    val AUC     best validation clip AUC and its epoch, for every fine-tuned run
    ROC         AUC and false-positive rate at a true-positive rate of 0.8 for the main model, center_delta,
                advframe_video01 and the baseline; the main model's ROC curve as LaTeX coordinates; where on
                the curve the main model lies above / below the others
    freeze      mean, min and max probability of lame under the freeze test
"""

import csv
import glob
import json
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score

FT = "runs/lameness_ft/"
N = "dinov3_ft4_720_center_delta_advframe_video01"
GRID = np.linspace(0, 1, 1001)  # false-positive rates for comparing ROC curves


def main_table():
    """Prints the test metrics of the main model and its correct lame / control clips."""
    with open(FT + N + "/metrics_metacentrum.json") as file:
        metrics = json.load(file)["test"]

    print("== main table / subgroups")
    for key in ["clip", "video", "cow", "clip_clinical", "clip_induced", "clip_static", "clip_handheld"]:
        values = metrics[key]
        print(f"{key:14s}", {name: round(values[name], 3) for name in ("n", "auc", "bal_acc", "sens", "spec")
                             if name in values})

    with open(FT + N + "/test_clips_metacentrum.csv") as file:
        rows = list(csv.DictReader(file))
    labels = np.array([int(row["label"]) for row in rows])
    probs = np.array([float(row["prob"]) for row in rows])
    print("lame correct", int(((probs >= .5) & (labels == 1)).sum()), "/", int(labels.sum()),
          " control correct", int(((probs < .5) & (labels == 0)).sum()), "/", int((labels == 0).sum()))


def best_val_auc():
    """Prints the best validation clip AUC and its epoch for every run (log.csv / log_metacentrum.csv)."""
    print("== best val AUC per run (log.csv / log_metacentrum.csv)")
    for path in sorted(glob.glob(FT + "dinov3_ft4_720*/log*.csv")):
        if "local_stopped" in path or "backup" in path:
            continue
        with open(path) as file:
            log = list(csv.DictReader(file))
        if not log or "val_auc" not in log[0]:
            continue

        best = max(log, key=lambda row: float(row["val_auc"]))
        # run name without "dinov3_ft4_720_" (the baseline has nothing after it)
        run_name = path.split("/")[2][15:] or "baseline"
        print(f"  {run_name:40s} best ep {best['epoch']:>2s} val {float(best['val_auc']):.4f}  ({path.split('/')[-1]})")


def curve(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Labels and probabilities of a test prediction CSV under FT."""
    with open(FT + path) as file:
        rows = list(csv.DictReader(file))
    labels = np.array([int(row["label"]) for row in rows])
    probs = np.array([float(row["prob"]) for row in rows])
    return labels, probs


def tpr_at(labels: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """True-positive rate of the ROC curve at every false-positive rate of GRID."""
    fpr, tpr, _ = roc_curve(labels, probs)
    return np.array([tpr[fpr <= value].max() for value in GRID])


def roc_coordinates(labels: np.ndarray, probs: np.ndarray) -> list[tuple]:
    """Corner points of the ROC curve as a step function, for drawing it in LaTeX."""
    fpr, tpr, _ = roc_curve(labels, probs)
    points = [(0.0, 0.0)]
    for fpr_next, tpr_next in zip(fpr[1:], tpr[1:]):
        fpr_last, tpr_last = points[-1]
        # go right first, then up
        if fpr_next != fpr_last and tpr_next != tpr_last:
            points.append((fpr_next, tpr_last))
        points.append((fpr_next, tpr_next))
    return points


def sign_segments(differences: np.ndarray) -> list[list]:
    """Splits GRID into stretches where the difference is positive (1), negative (-1) or zero (0).

    Returns:
        list[list]: [sign, first FPR, last FPR] per stretch
    """
    segments = []
    current = None
    for value, difference in zip(GRID, differences):
        if difference > 1e-9:
            sign = 1
        elif difference < -1e-9:
            sign = -1
        else:
            sign = 0

        if current is None or sign != current[0]:
            current = [sign, value, value]
            segments.append(current)
        else:
            current[2] = value
    return segments


def roc():
    """Prints the ROC comparison and writes the main model's ROC coordinates."""
    print("== ROC")
    curves = {
        "cdadv": curve(N + "/test_clips_metacentrum.csv"),
        "cd": curve("dinov3_ft4_720_center_delta/test_clips.csv"),
        "adv": curve("dinov3_ft4_720_advframe_video01/test_clips_metacentrum.csv"),
        "base": curve("dinov3_ft4_720/test_clips.csv"),
    }
    for name, (labels, probs) in curves.items():
        fpr, tpr, _ = roc_curve(labels, probs)
        print(f"  {name:6s} AUC {roc_auc_score(labels, probs):.4f}  FPR at TPR>=0.8: {fpr[np.argmax(tpr >= 0.8)]:.3f}")

    points = roc_coordinates(*curves["cdadv"])
    with open("logs/thesis_cdadv/roc_cdadv.txt", "w") as file:
        file.write(" ".join(f"({x:.4f},{y:.4f})" for x, y in points))
    print("  roc coordinates:", len(points), "points -> logs/thesis_cdadv/roc_cdadv.txt")

    # where is the main model above the others? compare the TPR on a grid of FPR
    tprs = {name: tpr_at(*curves[name]) for name in curves}
    for other in ("cd", "adv", "base"):
        above = GRID[tprs["cdadv"] > tprs[other] + 1e-9]
        below = GRID[tprs["cdadv"] < tprs[other] - 1e-9]
        print(f"  cdadv vs {other}: above at {len(above)} / below at {len(below)} of 1001 FPR grid points;",
              "above ranges:", "")
        segments = sign_segments(tprs["cdadv"] - tprs[other])
        long_segments = [(sign, round(first, 3), round(last, 3)) for sign, first, last in segments
                         if last - first >= 0.01]
        print("     sign segments (1=cdadv above):", long_segments)


def freeze():
    """Prints the mean, min and max probability of lame under the freeze test."""
    print("== freeze: mean P(lame) under freeze")
    with open(f"runs/lameness_explain/{N}/tests_test.csv") as file:
        rows = [row for row in csv.DictReader(file) if row["condition"] == "freeze"]
    probs = np.array([float(row["prob"]) for row in rows])
    print("  freeze prob mean %.3f min %.3f max %.3f" % (probs.mean(), probs.min(), probs.max()))


if __name__ == "__main__":
    main_table()
    best_val_auc()
    roc()
    freeze()
