"""
Rows of the DINO results table (Table 7.4, tab:dino-all) for any per-clip prediction CSV, so the CNN and
BiLSTM go through the same evaluation as DINO.

    python table74.py --tex OUT.tex --caption "..." NAME=CSV[:COLUMN][@METADATA] ...

Per run:
    clip        AUC and balanced accuracy, with a 95 % cow-bootstrap interval (2000 draws, seed 0)
    video       AUC, balanced accuracy, sensitivity and specificity of the mean probability per source
                video and label
    cow         AUC of the mean probability per cow and label
All at a threshold of 0.5, computed with frozen_dino_train.summary, the code that produced the DINO metrics.
Labels, cows and videos come from cow_lameness_dataset/metadata.csv, so a CSV only needs the clip and the
probability. @METADATA replaces the labels by those of another metadata.csv (e.g. TrainSSH3's).
"""

import argparse
import csv
import sys
import numpy as np
from pathlib import Path

ROOT = Path("/home/ati/Desktop/cow")
sys.path.insert(0, str(ROOT / "Cow Detection"))
from frozen_dino_train import summary  # noqa: E402

PROBABILITY_COLUMNS = ("prob", "p_lame", "prob_stored_track", "prob_pipeline")
NUM_DRAWS = 2000

with open(ROOT / "cow_lameness_dataset" / "metadata.csv") as metadata_file:
    META = {row["clip"]: row for row in csv.DictReader(metadata_file)}


def bootstrap_balanced_accuracy(labels: np.ndarray, probs: np.ndarray, cow_ids: np.ndarray) -> list[float]:
    """Clip balanced accuracy at 0.5 on NUM_DRAWS resamples of the cows.

    Args:
        labels (np.ndarray): 1 = lame, per clip
        probs (np.ndarray): probability of lame, per clip
        cow_ids (np.ndarray): cow of each clip

    Returns:
        list[float]: balanced accuracy of every draw (draws with only one class are skipped)
    """
    cows = sorted(set(cow_ids))
    clips_of_cow = {cow: np.flatnonzero(cow_ids == cow) for cow in cows}
    rng = np.random.default_rng(0)

    balanced_accuracies = []
    while len(balanced_accuracies) < NUM_DRAWS:
        drawn_cows = rng.choice(cows, len(cows))
        selected = np.concatenate([clips_of_cow[cow] for cow in drawn_cows])

        # both classes are needed for a balanced accuracy
        if 0 < labels[selected].sum() < len(selected):
            predicted_lame = probs[selected] >= 0.5
            sensitivity = predicted_lame[labels[selected] == 1].mean()
            specificity = (~predicted_lame[labels[selected] == 0]).mean()
            balanced_accuracies.append((sensitivity + specificity) / 2)

    return balanced_accuracies


def row(path: str, column: str | None, metadata_path: str | None = None) -> dict:
    """Scores the test clips of one prediction CSV.

    Args:
        path (str): CSV with a clip column ("clip" or "clip_name") and a probability column
        column (str | None): probability column; None = the first of PROBABILITY_COLUMNS in the file
        metadata_path (str | None): metadata.csv with other labels (e.g. TrainSSH3's), None = the dataset's

    Returns:
        dict: number of clips, cows, videos and cow-states, and the scores of the table
    """
    # the labels may come from another metadata.csv, everything else from the dataset's
    if metadata_path is None:
        label_meta = META
    else:
        with open(metadata_path) as file:
            label_meta = {meta_row["clip"]: meta_row for meta_row in csv.DictReader(file)}

    with open(path) as file:
        prediction_rows = list(csv.DictReader(file))
    if column is None:
        column = next(name for name in PROBABILITY_COLUMNS if name in prediction_rows[0])
    if "clip" in prediction_rows[0]:
        clip_key = "clip"
    else:
        clip_key = "clip_name"

    preds = []
    for prediction in prediction_rows:
        clip = prediction[clip_key]
        if META[clip]["split"] != "test":
            continue
        preds.append(dict(clip=clip, prob=float(prediction[column]), label=int(label_meta[clip]["label"] == "lame"),
                          video=META[clip]["source_video"], cow_id=META[clip]["cow_id"],
                          source=META[clip]["source"], camera=META[clip]["camera"]))

    scores = summary(preds)
    labels = np.array([pred["label"] for pred in preds])
    probs = np.array([pred["prob"] for pred in preds])
    cow_ids = np.array([pred["cow_id"] for pred in preds])
    balanced_accuracies = bootstrap_balanced_accuracy(labels, probs, cow_ids)

    return dict(clips=len(preds), cows=len(set(cow_ids)), videos=scores["video"]["n"], cowstates=scores["cow"]["n"],
                clip_auc=scores["clip"]["auc"], clip_bal=scores["clip"]["bal_acc"],
                lo=np.percentile(balanced_accuracies, 2.5), hi=np.percentile(balanced_accuracies, 97.5),
                video_auc=scores["video"]["auc"], video_bal=scores["video"]["bal_acc"],
                video_sens=scores["video"]["sens"], video_spec=scores["video"]["spec"],
                cow_auc=scores["cow"]["auc"], clip_acc=scores["clip"]["acc"])


def latex_table(rows: list[dict], caption: str, label: str) -> str:
    """Builds the LaTeX table of the scored runs.

    Args:
        rows (list[dict]): results of row(), each with a "name"
        caption (str): table caption
        label (str): LaTeX label

    Returns:
        str: the table
    """
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Run & Test clips & Clip AUC & Clip bal.\ acc.\ (95\,\% CI) & Video AUC & Video bal.\ acc. & Video sens. & Video spec. & Cow AUC \\",
        r"\midrule",
    ]
    for result in rows:
        lines.append(f"{result['name']} & {result['clips']} & {result['clip_auc']:.3f} & "
                     f"{result['clip_bal']:.3f} ({result['lo']:.3f}--{result['hi']:.3f}) & "
                     f"{result['video_auc']:.3f} & {result['video_bal']:.3f} & {result['video_sens']:.3f} & "
                     f"{result['video_spec']:.3f} & {result['cow_auc']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("runs", nargs="+", help="NAME=CSV[:COLUMN][@METADATA with other labels]")
    parser.add_argument("--tex", help="write a LaTeX table here")
    parser.add_argument("--caption", default="")
    parser.add_argument("--label", default="tab:cnn-results")
    args = parser.parse_args()

    rows = []
    for spec in args.runs:
        # NAME=CSV[:COLUMN][@METADATA]
        name, rest = spec.split("=", 1)
        rest, _, metadata_path = rest.partition("@")
        path, _, column = rest.partition(":")

        result = row(path, column or None, metadata_path or None)
        result["name"] = name
        rows.append(result)
        print(f"{name:34s} {result['clips']:4d} clips {result['cows']:2d} cows {result['videos']:3d} videos "
              f"{result['cowstates']:2d} cow-states | "
              f"clip AUC {result['clip_auc']:.3f} bal {result['clip_bal']:.3f} ({result['lo']:.3f}-{result['hi']:.3f}) "
              f"acc {result['clip_acc']:.3f} | "
              f"video AUC {result['video_auc']:.3f} bal {result['video_bal']:.3f} sens {result['video_sens']:.3f} "
              f"spec {result['video_spec']:.3f} | "
              f"cow AUC {result['cow_auc']:.3f}")

    if args.tex:
        Path(args.tex).write_text(latex_table(rows, args.caption, args.label))
        print("->", args.tex)
