"""
Explain results of all comparable fine-tuned DINO models (baseline ep7, center_delta, the window-level and the
per-frame adversaries, the main model).

    python explain_table.py   (from the project folder) -> logs/explain_table.txt

Per model: clip AUC under every test condition of lameness_explain.py tests (normal, time changes, greyed
regions), for all, clinical and induced test clips, from runs/lameness_explain/<run>/tests_test.csv. Then the
freeze drop (AUC normal - AUC freeze, all clips) with a 95 % cow-bootstrap interval (2000 draws, seed 0).
"""

import csv
import numpy as np
from collections import defaultdict
from sklearn.metrics import roc_auc_score

E = "runs/lameness_explain/"
NUM_DRAWS = 2000
# test conditions, in table order
C = ["normal", "shuffle", "reverse", "freeze", "background", "cow", "head", "back", "tail", "front_legs", "hind_legs",
     "hooves"]

# model name: its folder under runs/lameness_explain (the baseline's results are in the folder itself)
M = {
    "baseline ep7": "",
    "center_delta": "dinov3_ft4_720_center_delta/",
    "adv_cow03 (window)": "dinov3_ft4_720_adv_cow03/",
    "adv_video03 (window)": "dinov3_ft4_720_adv_video03/",
    "adv_source03 (window)": "dinov3_ft4_720_adv_source03/",
}
for target in ["cow01", "cow03", "video01", "video03", "source01", "source03"]:
    M[f"advframe_{target}"] = f"dinov3_ft4_720_advframe_{target}/"
M["cd_advframe_video01"] = "dinov3_ft4_720_center_delta_advframe_video01/"


def load_tests(folder: str) -> tuple[dict, dict]:
    """Loads the explain tests of one model.

    Args:
        folder (str): model folder under E

    Returns:
        tuple[dict, dict]: {condition: {clip: probability}} and {clip: (label, source)}
    """
    probs = defaultdict(dict)
    meta = {}
    with open(E + folder + "tests_test.csv") as file:
        for row in csv.DictReader(file):
            probs[row["condition"]][row["clip"]] = float(row["prob"])
            meta[row["clip"]] = (int(row["label"]), row["source"])
    return probs, meta


if __name__ == "__main__":
    tests = {name: load_tests(folder) for name, folder in M.items()}

    # clips, labels and sources from the baseline (the same clips for every model)
    meta = tests["baseline ep7"][1]
    clips = sorted(meta)
    labels = np.array([meta[clip][0] for clip in clips])
    sources = np.array([meta[clip][1] for clip in clips])
    cow_ids = np.array([clip.split("_")[1] for clip in clips])

    def auc(name: str, condition: str, mask: np.ndarray = None) -> float:
        """Clip AUC of one model under one condition, on the clips in mask (None = all)."""
        probs = np.array([tests[name][0][condition][clip] for clip in clips])
        if mask is None:
            mask = np.ones(len(clips), bool)
        return roc_auc_score(labels[mask], probs[mask])

    # cow bootstrap, the same draws for every model
    cows = sorted(set(cow_ids))
    clips_of_cow = {cow: np.where(cow_ids == cow)[0] for cow in cows}
    rng = np.random.default_rng(0)
    draws = []
    while len(draws) < NUM_DRAWS:
        selected = np.concatenate([clips_of_cow[cow] for cow in rng.choice(cows, len(cows))])
        if 0 < labels[selected].sum() < len(selected):
            draws.append(selected)

    out = [f"{len(clips)} test clips, {len(cows)} cows; clip AUC per explain condition (grey masks from DLC keypoints, "
           "union over 8 frames; time conditions within 16-frame windows)", ""]

    # AUC per condition, for all, clinical and induced clips
    for title, mask in [("ALL", None), ("CLINICAL", sources == "clinical"), ("INDUCED", sources == "induced")]:
        if mask is None:
            num_clips = len(clips)
        else:
            num_clips = int(mask.sum())
        out.append(f"{title} ({num_clips} clips)")
        out.append(f"{'model':24s} " + " ".join(f"{condition[:10]:>10s}" for condition in C))
        for name in M:
            out.append(f"{name:24s} " + " ".join(f"{auc(name, condition, mask):10.3f}" for condition in C))
        out.append("")

    # freeze drop with its interval
    out.append("freeze drop (normal - freeze, all clips) with 95 % cow-bootstrap interval")
    for name in M:
        probs_normal = np.array([tests[name][0]["normal"][clip] for clip in clips])
        probs_freeze = np.array([tests[name][0]["freeze"][clip] for clip in clips])
        drops = []
        for selected in draws:
            drops.append(roc_auc_score(labels[selected], probs_normal[selected])
                         - roc_auc_score(labels[selected], probs_freeze[selected]))
        drop = auc(name, "normal") - auc(name, "freeze")
        out.append(f"{name:24s} {drop:+.3f} [{np.percentile(drops, 2.5):+.3f}, {np.percentile(drops, 97.5):+.3f}]")

    with open("logs/explain_table.txt", "w") as file:
        file.write("\n".join(out) + "\n")
    print("\n".join(out))
