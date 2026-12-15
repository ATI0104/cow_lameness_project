"""
Combined table of the fine-tuned DINO models with and without identity adversaries.

    python adv_table.py   (from the project folder) -> logs/adv_table.txt

Per model: test clip AUC and balanced accuracy (cutoff 0.5) with 95 % cow-bootstrap intervals (2000 draws,
seed 0), and the paired bootstrap difference of the clip AUC against baseline ep7 and center_delta (the same
draws for every model). Only the clips that all models scored are used.
"""

import csv
import numpy as np
from sklearn.metrics import roc_auc_score

FT = "runs/lameness_ft/"
NUM_DRAWS = 2000
REFERENCES = ["baseline ep7", "center_delta"]

# model name: its test predictions under FT (baseline ep3 is left out: not the run's validation-chosen epoch)
M = {
    "baseline ep7": "dinov3_ft4_720/test_clips.csv",
    "center_delta": "dinov3_ft4_720_center_delta/test_clips.csv",
    "adv_cow03 (window)": "dinov3_ft4_720_adv_cow03/test_clips.csv",
    "adv_video03 (window)": "dinov3_ft4_720_adv_video03/test_clips.csv",
    "adv_source03 (window)": "dinov3_ft4_720_adv_source03/test_clips.csv",
}
for target in ["cow01", "cow03", "video01", "video03", "source01", "source03"]:
    M[f"advframe_{target}"] = f"dinov3_ft4_720_advframe_{target}/test_clips_metacentrum.csv"
M["cd_advframe_video01"] = "dinov3_ft4_720_center_delta_advframe_video01/test_clips_metacentrum.csv"


def bal(labels: np.ndarray, probs: np.ndarray) -> float:
    """Balanced accuracy at a threshold of 0.5."""
    predicted_lame = probs >= 0.5
    return (predicted_lame[labels == 1].mean() + (~predicted_lame[labels == 0]).mean()) / 2


def interval(values: np.ndarray) -> str:
    """95 % interval of bootstrap values as text."""
    return f"[{np.percentile(values, 2.5):.3f}, {np.percentile(values, 97.5):.3f}]"


if __name__ == "__main__":
    # predictions of every model, on the clips common to all of them
    predictions = {}
    clips = None
    for name, path in M.items():
        with open(FT + path) as file:
            predictions[name] = {row["clip"]: row for row in csv.DictReader(file)}
        if clips is None:
            clips = set(predictions[name])
        else:
            clips = clips & set(predictions[name])
    clips = sorted(clips)

    reference = predictions["baseline ep7"]
    labels = np.array([int(reference[clip]["label"]) for clip in clips])
    cow_ids = np.array([reference[clip]["cow_id"] for clip in clips])
    probs = {name: np.array([float(predictions[name][clip]["prob"]) for clip in clips]) for name in M}

    # cow bootstrap, the same draws for every model
    cows = sorted(set(cow_ids))
    clips_of_cow = {cow: np.where(cow_ids == cow)[0] for cow in cows}
    rng = np.random.default_rng(0)
    draws = []
    while len(draws) < NUM_DRAWS:
        selected = np.concatenate([clips_of_cow[cow] for cow in rng.choice(cows, len(cows))])
        if 0 < labels[selected].sum() < len(selected):
            draws.append(selected)

    # AUC and balanced accuracy of every model on every draw
    boot_auc = {}
    boot_bal = {}
    for name in M:
        boot_auc[name] = np.array([roc_auc_score(labels[selected], probs[name][selected]) for selected in draws])
        boot_bal[name] = np.array([bal(labels[selected], probs[name][selected]) for selected in draws])

    out = [f"{len(clips)} test clips (common to all models), {len(cows)} cows, 2000 cow-bootstrap draws",
           f"{'model':24s} {'clip AUC':>8s} {'95% CI':>16s} {'bal.acc':>7s} {'95% CI':>16s} | "
           f"dAUC vs baseline ep7 / center_delta"]
    for name in M:
        auc = roc_auc_score(labels, probs[name])
        balanced_accuracy = bal(labels, probs[name])

        # paired difference against each reference model, starred when its interval is above 0
        differences = []
        for reference_name in REFERENCES:
            if reference_name == name:
                differences.append(f"{'-':>23s}")
                continue
            draw_differences = boot_auc[name] - boot_auc[reference_name]
            lo = np.percentile(draw_differences, 2.5)
            hi = np.percentile(draw_differences, 97.5)
            if lo > 0:
                star = "*"
            else:
                star = " "
            difference = auc - roc_auc_score(labels, probs[reference_name])
            differences.append(f"{difference:+.3f} [{lo:+.3f},{hi:+.3f}]{star}")

        out.append(f"{name:24s} {auc:8.3f} {interval(boot_auc[name]):>16s} {balanced_accuracy:7.3f} "
                   f"{interval(boot_bal[name]):>16s} | " + " ".join(differences))
    out.append("* = 95 % interval of the paired difference above 0 (no correction for multiple comparisons)")

    with open("logs/adv_table.txt", "w") as file:
        file.write("\n".join(out) + "\n")
    print("\n".join(out))
