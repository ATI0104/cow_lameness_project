"""
Side-view-trained models on the front/back test clips, next to the all-view models.

    python frontback_table.py   -> logs/discussion/frontback_table.{txt,md} and sideview_table.tex

One table for DINO (main model setting), CNN and BiLSTM. Per model on the front/back test clips:
clip AUROC with a 95 % cow-bootstrap interval (1000 draws, seed 0), the same split into static and
handheld cameras, balanced accuracy at 0.5 and cow AUROC; plus the clip AUROC on the side test clips
for comparison. Standard labels for every model (cow_lameness_dataset/metadata.csv: induced score 1 =
lame). Models whose predictions do not exist yet are listed as pending.
"""

import glob
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
FT = ROOT / "runs/lameness_ft"
CNN = ROOT / "runs/cnn"
LSTM = ROOT / "runs/lstm"

TEX_NAME = {
    "cd_advframe_video01 (main)": r"DINO (\texttt{cd\_advframe\_video01})",
    "TrainC": "CNN TrainC",
    "TrainSSH": "CNN TrainSSH",
    "TrainSSH3 (score 1 = lame)": "CNN TrainSSH3",
    "TrainSS": "CNN TrainSS",
    "Isaac (lstm_cv.py)": "BiLSTM",
}
MD_HEADER = [
    "| Family | Model | Trained on | Front/back AUROC (95% CI) | FB static | FB handheld | FB bal. acc | FB cow AUROC | Side AUROC |",
    "|---|---|---|---|---|---|---|---|---|",
]
TEX_HEAD = r"""\begin{table}[h]
\centering
\caption{Side-view-trained classifiers tested on the front/back views. Every model was trained on the views given in the second column and tested on all 162 front/back test clips (12 cows; 88 from static and 74 from handheld cameras), none of which it saw in training when trained on side views only; the all-view models are shown for comparison. Clip AUC with 95\,\% interval from resampling cows; balanced accuracy at the threshold of 0.5; cow AUC on the mean probability per cow and label. Side: clip AUC on the 662 side test clips. Standard labels for every model (induced score 1 = lame); CNN TrainSSH3 was retrained with these labels. DINO: main model setting; the side + static run was chosen at epoch 2 by its validation set. BiLSTM: Isaac's training code; the side runs score the test set, which its original protocol kept for the all-view model only.}
\label{tab:sideview-frontback}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
 & & \multicolumn{5}{c}{Front/back test clips} & Side \\
\cmidrule(lr){3-7}
Model & Trained on & Clip AUC (95\,\% CI) & Static & Handheld & Bal.\ acc. & Cow AUC & Clip AUC \\
\midrule
"""
TEX_TAIL = r"""\bottomrule
\end{tabular}}
\end{table}
"""


def dino_side(name: str) -> pd.DataFrame | None:
    """Loads the test predictions of a side-trained DINO run.

    The side clips come from the run's own test predictions, the front/back clips from split_predict.py.

    Args:
        name (str): run folder under runs/lameness_ft

    Returns:
        pd.DataFrame | None: columns clip, p; None if the front/back predictions don't exist yet
    """
    front_back_files = sorted(glob.glob(str(FT / name / "test_front_back_clips_ep*.csv")))
    if not front_back_files:
        return None

    # all side clips, if they were scored separately
    side_files = sorted(glob.glob(str(FT / name / "test_side_clips_ep*.csv")))
    if side_files:
        side = pd.read_csv(side_files[-1])[["clip", "prob"]]
    else:
        side = pd.read_csv(FT / name / "test_clips.csv")[["clip", "prob"]]

    front_back = pd.read_csv(front_back_files[-1])[["clip", "prob"]]
    return pd.concat([side, front_back]).rename(columns={"prob": "p"})


def csv(path: Path, column: str) -> pd.DataFrame | None:
    """Loads one probability column of a prediction CSV.

    Args:
        path (Path): prediction CSV with a "clip" column
        column (str): probability column

    Returns:
        pd.DataFrame | None: columns clip, p; None if the file doesn't exist
    """
    if not Path(path).exists():
        return None
    return pd.read_csv(path)[["clip", column]].rename(columns={column: "p"})


# (family, model, trained on, loader)
ROWS = [
    ("DINO", "cd_advframe_video01 (main)", "all views", lambda: csv(ROOT / "runs/predictions/dino_test_classified.csv", "p_lame")),
    ("DINO", "cd_advframe_video01 (main)", "side", lambda: dino_side("dinov3_ft4_720_center_delta_advframe_video01_side")),
    ("DINO", "cd_advframe_video01 (main)", "side + static", lambda: dino_side("dinov3_ft4_720_center_delta_advframe_video01_side_static")),
    ("CNN", "TrainC", "all views", lambda: csv(CNN / "TrainC_cpu/test_probs.csv", "p_lame")),
    ("CNN", "TrainSSH", "side", lambda: csv(CNN / "TrainSSH_cpu/test_probs_allviews.csv", "p_lame")),
    ("CNN", "TrainSSH3 (score 1 = lame)", "side", lambda: csv(CNN / "TrainSSH3_std_cpu/test_probs.csv", "p_lame")),
    ("CNN", "TrainSS", "side + static", lambda: csv(CNN / "TrainSS_cpu/test_probs_allviews.csv", "p_lame")),
    ("BiLSTM", "Isaac (lstm_cv.py)", "all views", lambda: csv(LSTM / "isaac_all/test_predictions.csv", "p")),
    ("BiLSTM", "Isaac (lstm_cv.py)", "side", lambda: csv(LSTM / "isaac_side/test_predictions.csv", "p")),
    ("BiLSTM", "Isaac (lstm_cv.py)", "side + static", lambda: csv(LSTM / "isaac_side_static/test_predictions.csv", "p")),
]


def boot_auc(clips: pd.DataFrame, num_draws: int = 1000, seed: int = 0) -> np.ndarray:
    """95 % interval of the clip AUROC over resampled cows.

    Args:
        clips (pd.DataFrame): columns cow_id, y, p
        num_draws (int): number of bootstrap draws
        seed (int): random seed

    Returns:
        np.ndarray: [2.5th, 97.5th] percentile
    """
    rng = np.random.default_rng(seed)
    clips_of_cow = {cow: group for cow, group in clips.groupby("cow_id")}
    cows = np.array(list(clips_of_cow))

    aucs = []
    for _ in range(num_draws):
        sample = pd.concat([clips_of_cow[cow] for cow in rng.choice(cows, len(cows))])
        # draws with only one class have no AUROC
        if sample["y"].nunique() == 2:
            aucs.append(roc_auc_score(sample["y"], sample["p"]))

    return np.percentile(aucs, [2.5, 97.5])


def bal_acc(clips: pd.DataFrame) -> float:
    """Balanced accuracy at a threshold of 0.5 (columns y, p)."""
    predicted_lame = clips["p"] >= 0.5
    sensitivity = predicted_lame[clips["y"] == 1].mean()
    specificity = (~predicted_lame[clips["y"] == 0]).mean()
    return (sensitivity + specificity) / 2


if __name__ == "__main__":
    meta = pd.read_csv(ROOT / "cow_lameness_dataset/metadata.csv")
    meta = meta[meta["split"] == "test"][["clip", "cow_id", "label", "view", "camera"]]
    meta["y"] = (meta["label"] == "lame").astype(int)
    # predictions must cover every front/back test clip
    num_front_back = int((meta["view"] == "front_back").sum())

    md = list(MD_HEADER)
    tex = []
    lines = []
    last_family = None
    for family, model, trained_on, load in ROWS:
        predictions = load()
        if predictions is None:
            md.append(f"| {family} | {model} | {trained_on} | pending | | | | | |")
            continue

        clips = meta.merge(predictions, on="clip")
        front_back = clips[clips["view"] == "front_back"]
        side = clips[clips["view"] == "side"]
        if len(front_back) != num_front_back:
            md.append(f"| {family} | {model} | {trained_on} | only {len(front_back)} front/back clips | | | | | |")
            continue

        lo, hi = boot_auc(front_back)
        subsets = [("fb", front_back),
                   ("fbs", front_back[front_back["camera"] == "static"]),
                   ("fbh", front_back[front_back["camera"] == "handheld"]),
                   ("side", side)]
        auc = {key: roc_auc_score(subset["y"], subset["p"]) for key, subset in subsets}
        per_cow = front_back.groupby(["cow_id", "y"])["p"].mean().reset_index()
        cow_auc = roc_auc_score(per_cow["y"], per_cow["p"])
        balanced_accuracy = bal_acc(front_back)

        md.append(f"| {family} | {model} | {trained_on} | {auc['fb']:.3f} ({lo:.3f}-{hi:.3f}) | {auc['fbs']:.3f} | "
                  f"{auc['fbh']:.3f} | {balanced_accuracy:.3f} | {cow_auc:.3f} | {auc['side']:.3f} |")

        # a rule between the model families
        if last_family and family != last_family:
            tex.append(r"\midrule")
        last_family = family
        tex.append(f"{TEX_NAME[model]} & {trained_on} & {auc['fb']:.3f} ({lo:.3f}--{hi:.3f}) & {auc['fbs']:.3f} & "
                   f"{auc['fbh']:.3f} & {balanced_accuracy:.3f} & {cow_auc:.3f} & {auc['side']:.3f} \\\\")

        lines.append(f"{family:6s} {model:28s} {trained_on:16s} FB {auc['fb']:.3f} [{lo:.3f},{hi:.3f}] "
                     f"static {auc['fbs']:.3f} handheld {auc['fbh']:.3f} bal {balanced_accuracy:.3f} "
                     f"cow {cow_auc:.3f} | side {auc['side']:.3f} (n {len(side)})")

    out = ROOT / "logs/discussion/frontback_table"
    Path(f"{out}.md").write_text("\n".join(md) + "\n")
    Path(f"{out}.txt").write_text("\n".join(lines) + "\n")
    (ROOT / "sideview_table.tex").write_text(TEX_HEAD + "\n".join(tex) + "\n" + TEX_TAIL)
    print("\n".join(md))
