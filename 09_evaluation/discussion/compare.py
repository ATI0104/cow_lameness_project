"""
CNN vs BiLSTM vs DINO (main model) on the 824 test clips, for the discussion (Section 8.1).

    python compare.py   -> logs/discussion/compare.{txt,json} and runs/predictions/<name>_test_classified.csv

Per classifier: clip, video and cow AUC (video = source video x label, cow = cow x label, the 27 cow-states,
as in frozen_dino_train.summary), and accuracy and balanced accuracy at three thresholds:
    0.5        the default
    val        the threshold with the best balanced accuracy on the classifier's validation predictions
               (DINO: validation split; CNN: its validation split), applied to the test clips
    test-opt   the best balanced accuracy on the test clips themselves: an optimistic upper bound, as it
               has seen the test labels
Cow-bootstrap 95 % intervals (2000 draws, seed 0) for the clip AUC and the accuracy at 0.5. Then per source,
camera and view, and the induced clips per lameness score (0 = control, 1 = mild, 2, 3): clips and
cow-states misclassified at each threshold.

Inputs: PRED[name] = (test CSV, validation CSV or None, column with P(lame)); missing files are skipped.
The classified CSV has the clip, p_lame, the confidence (probability of the predicted class) and the class
at each threshold.
"""

import csv
import json
import numpy as np
from collections import defaultdict
from pathlib import Path
from sklearn.metrics import roc_auc_score

ROOT = Path("/home/ati/Desktop/cow")
FT = ROOT / "runs" / "lameness_ft"
NUM_DRAWS = 2000
SEVERITIES = ("0", "1", "2", "3")

# name: (test file, validation file, probability column)
PRED = {
    "DINO (cd_advframe_video01)": (FT / "dinov3_ft4_720_center_delta_advframe_video01" / "test_clips_metacentrum.csv",
                                   FT / "dinov3_ft4_720_center_delta_advframe_video01" / "val_clips_ep7.csv", "prob"),
    # no validation threshold for the BiLSTM: its final model was trained on train + val, so the threshold can only
    # be found on the test set ("--" in the table, explained in the caption)
    "BiLSTM": (ROOT / "runs" / "pipeline" / "lstm" / "pipeline_test.csv", None, "prob_stored_track"),
    # TrainC (all views), CPU rerun: 3-seed ensemble, its validation split chose the epochs (early stopping)
    "CNN": (ROOT / "runs" / "cnn" / "TrainC_cpu" / "test_probs.csv", ROOT / "runs" / "cnn" / "TrainC_cpu" / "val_probs.csv", "p_lame"),
}

with open(ROOT / "cow_lameness_dataset" / "metadata.csv") as metadata_file:
    META = {row["clip"]: row for row in csv.DictReader(metadata_file)}
with open(ROOT / "final_dataset" / "dataset.csv") as dataset_file:
    SEV = {row["clip"]: row["severity"] for row in csv.DictReader(dataset_file)}


def load(path: Path | None, column: str) -> dict | None:
    """Loads the probabilities of a prediction CSV.

    Args:
        path (Path | None): CSV with a "clip" (or "clip_name") column
        column (str): probability column (p_lame or prob if the file doesn't have it)

    Returns:
        dict | None: {clip: probability}; None if there is no file
    """
    if path is None or not Path(path).exists():
        return None

    probs = {}
    with open(path) as file:
        for row in csv.DictReader(file):
            clip = row.get("clip") or row.get("clip_name")
            if column in row:
                probs[clip] = float(row[column])
            else:
                probs[clip] = float(row.get("p_lame", row.get("prob")))
    return probs


def bal(labels: np.ndarray, probs: np.ndarray, threshold: float) -> float:
    """Balanced accuracy at a threshold."""
    predicted_lame = probs >= threshold
    return (predicted_lame[labels == 1].mean() + (~predicted_lame[labels == 0]).mean()) / 2


def best_t(labels: np.ndarray, probs: np.ndarray) -> float:
    """Threshold with the highest balanced accuracy.

    The candidates are the midpoints between the sorted scores; of equally good thresholds the one closest to
    0.5 is taken.

    Args:
        labels (np.ndarray): 1 = lame
        probs (np.ndarray): probability of lame

    Returns:
        float: the threshold
    """
    scores = np.unique(probs)
    candidates = np.r_[scores[0] - 1e-9, (scores[1:] + scores[:-1]) / 2, scores[-1] + 1e-9]
    balanced_accuracies = np.array([bal(labels, probs, threshold) for threshold in candidates])
    best = np.flatnonzero(balanced_accuracies >= balanced_accuracies.max() - 1e-12)
    return float(candidates[best[np.argmin(np.abs(candidates[best] - 0.5))]])


def group_auc(clips: list[str], probs: np.ndarray, key: str) -> tuple[float, int]:
    """AUC of the mean probability per group and label.

    Args:
        clips (list[str]): clip names
        probs (np.ndarray): probability of lame per clip
        key (str): "source_video" (video level) or "cow" (cow level)

    Returns:
        tuple[float, int]: AUC and number of groups (group x label)
    """
    groups = defaultdict(list)
    for clip, prob in zip(clips, probs):
        meta = META[clip]
        if key == "source_video":
            group = meta[key]
        elif key == "cow":
            group = meta["cow_id"]
        else:
            group = None
        groups[group, meta["label"]].append(prob)

    keys = list(groups)
    labels = [group_key[1] == "lame" for group_key in keys]
    mean_probs = [np.mean(groups[group_key]) for group_key in keys]
    return roc_auc_score(labels, mean_probs), len(keys)


def interval(values: list) -> str:
    """95 % interval of bootstrap values as text."""
    return f"[{np.percentile(values, 2.5):.3f}, {np.percentile(values, 97.5):.3f}]"


def cow_bootstrap(labels: np.ndarray, probs: np.ndarray, cow_ids: np.ndarray) -> tuple[list, list]:
    """Clip AUC and accuracy at 0.5 on NUM_DRAWS resamples of the cows.

    Args:
        labels (np.ndarray): 1 = lame
        probs (np.ndarray): probability of lame
        cow_ids (np.ndarray): cow of each clip

    Returns:
        tuple[list, list]: AUC and accuracy of every draw (draws with only one class are skipped)
    """
    cows = sorted(set(cow_ids))
    clips_of_cow = {cow: np.flatnonzero(cow_ids == cow) for cow in cows}
    rng = np.random.default_rng(0)

    aucs = []
    accuracies = []
    while len(aucs) < NUM_DRAWS:
        selected = np.concatenate([clips_of_cow[cow] for cow in rng.choice(cows, len(cows))])
        if 0 < labels[selected].sum() < len(selected):
            aucs.append(roc_auc_score(labels[selected], probs[selected]))
            accuracies.append(((probs[selected] >= 0.5) == labels[selected]).mean())
    return aucs, accuracies


def subgroup_lines(clips: list[str], labels: np.ndarray, probs: np.ndarray, thresholds: dict) -> list[str]:
    """Clip AUC, accuracy at 0.5 (and at the validation threshold) and median probabilities per source,
    camera and view."""
    lines = []
    for key in ("source", "camera", "view"):
        for value in sorted({META[clip][key] for clip in clips}):
            in_group = np.array([META[clip][key] == value for clip in clips])

            accuracy_parts = []
            for name, threshold in thresholds.items():
                if name != "test-opt":
                    group_accuracy = ((probs[in_group] >= threshold) == labels[in_group]).mean()
                    accuracy_parts.append(f"acc@{name} {group_accuracy:.3f}")

            auc = roc_auc_score(labels[in_group], probs[in_group])
            median_control = np.median(probs[in_group & (labels == 0)])
            median_lame = np.median(probs[in_group & (labels == 1)])
            lines.append(f"  {key}={value:10s} {in_group.sum():4d} clips: AUC {auc:.3f}, {', '.join(accuracy_parts)}, "
                         f"median P control {median_control:.2f} / lame {median_lame:.2f}")
    return lines


def severity_lines(clips: list[str], labels: np.ndarray, probs: np.ndarray, cow_ids: np.ndarray,
                   thresholds: dict) -> list[str]:
    """Induced clips and cow-states misclassified at each threshold, per lameness score."""
    lines = ["  induced by severity (0 = control, 1 = mild): clips misclassified / cow-states misclassified "
             "(mean P per cow x severity)"]
    for severity in SEVERITIES:
        indices = [index for index, clip in enumerate(clips)
                   if META[clip]["source"] == "induced" and SEV.get(clip) == severity]
        if not indices:
            continue

        probs_of_cow = defaultdict(list)
        for index in indices:
            probs_of_cow[cow_ids[index]].append(probs[index])

        parts = []
        for name, threshold in thresholds.items():
            wrong_clips = sum((probs[index] >= threshold) != labels[index] for index in indices)
            wrong_cows = sum((np.mean(cow_probs) >= threshold) != (severity != "0")
                             for cow_probs in probs_of_cow.values())
            parts.append(f"@{name} {wrong_clips}/{len(indices)} clips, {wrong_cows}/{len(probs_of_cow)} cows")
        lines.append(f"    severity {severity}: median P {np.median(probs[indices]):.2f}; " + "; ".join(parts))
    return lines


def write_classified(path: Path, clips: list[str], probs: np.ndarray, thresholds: dict):
    """Writes the per-clip predictions with the class at every threshold.

    Args:
        path (Path): output CSV
        clips (list[str]): clip names
        probs (np.ndarray): probability of lame per clip
        thresholds (dict): {name: threshold}
    """
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["clip", "p_lame", "confidence"] + [f"class_{name}" for name in thresholds]
                        + ["label", "source", "severity", "cow_id"])
        for clip, prob in zip(clips, probs):
            classes = []
            for threshold in thresholds.values():
                if prob >= threshold:
                    classes.append("lame")
                else:
                    classes.append("sound")
            writer.writerow([clip, round(prob, 5), round(max(prob, 1 - prob), 5)] + classes
                            + [META[clip]["label"], META[clip]["source"], SEV.get(clip, ""), META[clip]["cow_id"]])


if __name__ == "__main__":
    lines = []
    summary = {}
    for name, (test_path, val_path, column) in PRED.items():
        test_probs = load(test_path, column)
        if test_probs is None:
            lines.append(f"== {name}: no test predictions ({test_path}) -> skipped\n")
            continue

        clips = sorted(clip for clip in test_probs if clip in META and META[clip]["split"] == "test")
        labels = np.array([META[clip]["label"] == "lame" for clip in clips], int)
        probs = np.array([test_probs[clip] for clip in clips])

        # thresholds: the default, the best on the test clips, and the best on the validation predictions
        val_probs = load(val_path, column)
        thresholds = {"0.5": 0.5, "test-opt": best_t(labels, probs)}
        if val_probs is not None:
            val_clips = [clip for clip in val_probs if clip in META]
            val_labels = np.array([META[clip]["label"] == "lame" for clip in val_clips], int)
            thresholds["val"] = best_t(val_labels, np.array([val_probs[clip] for clip in val_clips]))

        cow_ids = np.array([META[clip]["cow_id"] for clip in clips])
        auc_draws, accuracy_draws = cow_bootstrap(labels, probs, cow_ids)
        auc_clip = roc_auc_score(labels, probs)
        auc_video, num_videos = group_auc(clips, probs, "source_video")
        auc_cow, num_cows = group_auc(clips, probs, "cow")
        result = dict(clips=len(clips), lame=int(labels.sum()), auc_clip=auc_clip, auc_clip_ci=interval(auc_draws),
                      auc_video=auc_video, n_video=num_videos, auc_cow=auc_cow, n_cow=num_cows,
                      acc05_ci=interval(accuracy_draws), thresholds={})

        if val_probs is not None:
            val_status = "yes"
        else:
            val_status = "MISSING"
        lines.append(f"== {name}: {len(clips)} test clips ({labels.sum()} lame), {len(set(cow_ids))} cows, "
                     f"validation predictions: {val_status}")
        lines.append(f"AUC clip {auc_clip:.3f} {interval(auc_draws)} | video {auc_video:.3f} ({num_videos} video x label) "
                     f"| cow {auc_cow:.3f} ({num_cows} cow-states)")

        for threshold_name, threshold in thresholds.items():
            predicted_lame = probs >= threshold
            scores = dict(t=threshold, acc=float((predicted_lame == labels).mean()),
                          bal_acc=float(bal(labels, probs, threshold)),
                          sens=float(predicted_lame[labels == 1].mean()),
                          spec=float((~predicted_lame[labels == 0]).mean()))
            result["thresholds"][threshold_name] = scores

            # the interval only exists for 0.5
            if threshold_name == "0.5":
                accuracy_interval = " " + interval(accuracy_draws)
            else:
                accuracy_interval = ""
            lines.append(f"  threshold {threshold_name:8s} = {threshold:.3f}: acc {scores['acc']:.3f}{accuracy_interval}, "
                         f"bal.acc {scores['bal_acc']:.3f}, sens {scores['sens']:.3f}, spec {scores['spec']:.3f}")

        lines += subgroup_lines(clips, labels, probs, thresholds)
        lines += severity_lines(clips, labels, probs, cow_ids, thresholds)
        summary[name] = result

        out = ROOT / "runs" / "predictions" / (name.split(" ")[0].lower() + "_test_classified.csv")
        write_classified(out, clips, probs, thresholds)
        lines.append(f"  -> {out}\n")

    text = "\n".join(lines)
    (ROOT / "logs" / "discussion" / "compare.txt").write_text(text + "\n")
    (ROOT / "logs" / "discussion" / "compare.json").write_text(json.dumps(summary, indent=1))
    print(text)
