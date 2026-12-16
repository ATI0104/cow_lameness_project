"""
Numbers and LaTeX tables for the discussion section "Comparison on the complete test set" (Section 8.1).

    python discussion_tables.py   -> logs/discussion/discussion_tables.tex, discussion_paired.json + printout

Classifiers: the DINO main model (cd_advframe_video01), the CNN (TrainC, CPU rerun) and the BiLSTM
(lstm_final.pt on the stored tracks), all on the 824 test clips. The thresholds and the clip/video/cow AUCs
come from logs/discussion/compare.json (compare.py), the rest is recomputed from
runs/predictions/*_test_classified.csv:
    paired differences  clip AUC and accuracy at 0.5 between two classifiers, with a paired cow bootstrap
                        (2000 draws, seed 0)
    per source          clip AUC, accuracy at 0.5 and median probability of the control and lame clips
    severity            induced clips and cows misclassified at 0.5, per lameness score
"""

import csv
import json
import numpy as np
from collections import defaultdict
from pathlib import Path
from sklearn.metrics import roc_auc_score

R = Path("/home/ati/Desktop/cow")
CLASSIFIERS = ("DINO", "CNN", "BiLSTM")
# name in compare.json, and prefix of the prediction file
NAMES = {"DINO": "DINO (cd_advframe_video01)", "CNN": "CNN", "BiLSTM": "BiLSTM"}
F = {"DINO": "dino", "CNN": "cnn", "BiLSTM": "bilstm"}
PAIRS = [("DINO", "CNN"), ("DINO", "BiLSTM"), ("CNN", "BiLSTM")]
SEVERITIES = ("0", "1", "2", "3")
SEVERITY_LABELS = {"0": "0 (control)", "1": "1 (mild)", "2": "2", "3": "3"}
NUM_DRAWS = 2000


def accuracy(probs: np.ndarray, labels: np.ndarray, threshold: float, subset=slice(None)) -> float:
    """Share of the clips (in subset) whose prediction at the threshold matches the label."""
    return float(((probs[subset] >= threshold) == labels[subset]).mean())


def cow_bootstrap_draws(cow_ids: np.ndarray, labels: np.ndarray) -> list[np.ndarray]:
    """Resamples the cows NUM_DRAWS times, the same draws for every classifier (paired bootstrap).

    Args:
        cow_ids (np.ndarray): cow of each clip
        labels (np.ndarray): 1 = lame, per clip

    Returns:
        list[np.ndarray]: clip indices of every draw (draws with only one class are skipped)
    """
    cows = sorted(set(cow_ids))
    clips_of_cow = {cow: np.flatnonzero(cow_ids == cow) for cow in cows}
    rng = np.random.default_rng(0)

    draws = []
    while len(draws) < NUM_DRAWS:
        selected = np.concatenate([clips_of_cow[cow] for cow in rng.choice(cows, len(cows))])
        if 0 < labels[selected].sum() < len(selected):
            draws.append(selected)
    return draws


def paired_differences(probs: dict, labels: np.ndarray, draws: list[np.ndarray]) -> list[tuple]:
    """Differences in clip AUC and accuracy at 0.5 between two classifiers, with 95 % intervals.

    Args:
        probs (dict): {classifier: probability per clip}
        labels (np.ndarray): 1 = lame, per clip
        draws (list[np.ndarray]): clip indices of the bootstrap draws

    Returns:
        list[tuple]: (classifier a, classifier b, metric, a - b, lower bound, upper bound)
    """
    results = []
    print("== paired differences (cow bootstrap)")
    for first, second in PAIRS:
        auc_differences = []
        accuracy_differences = []
        for selected in draws:
            auc_differences.append(roc_auc_score(labels[selected], probs[first][selected])
                                   - roc_auc_score(labels[selected], probs[second][selected]))
            accuracy_differences.append(accuracy(probs[first], labels, .5, selected)
                                        - accuracy(probs[second], labels, .5, selected))

        auc_difference = roc_auc_score(labels, probs[first]) - roc_auc_score(labels, probs[second])
        accuracy_difference = accuracy(probs[first], labels, .5) - accuracy(probs[second], labels, .5)
        metrics = [("clip AUC", np.array(auc_differences), auc_difference),
                   ("acc@0.5", np.array(accuracy_differences), accuracy_difference)]

        for metric, differences, difference in metrics:
            lo, hi = np.percentile(differences, [2.5, 97.5])
            # a star when the interval excludes zero
            if lo > 0 or hi < 0:
                star = " *"
            else:
                star = ""
            print(f"  {first} - {second} {metric}: {difference:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")
            results.append((first, second, metric, difference, lo, hi))
    return results


def per_source(probs: dict, labels: np.ndarray, sources: np.ndarray) -> dict:
    """Clip AUC, accuracy at 0.5 and median probability of the control and lame clips, per source.

    Args:
        probs (dict): {classifier: probability per clip}
        labels (np.ndarray): 1 = lame, per clip
        sources (np.ndarray): clinical or induced, per clip

    Returns:
        dict: {(classifier, source): {"auc", "acc", "med0", "med1"}}
    """
    results = {}
    print("== per source")
    for classifier in probs:
        for source in ("clinical", "induced"):
            in_source = sources == source
            result = dict(auc=roc_auc_score(labels[in_source], probs[classifier][in_source]),
                          acc=accuracy(probs[classifier], labels, .5, in_source),
                          med0=np.median(probs[classifier][in_source & (labels == 0)]),
                          med1=np.median(probs[classifier][in_source & (labels == 1)]))
            results[classifier, source] = result
            print(f"  {classifier:7s} {source:9s} AUC {result['auc']:.3f} acc {result['acc']:.3f} "
                  f"median P control {result['med0']:.2f} lame {result['med1']:.2f}")
    return results


def per_severity(probs: dict, labels: np.ndarray, sources: np.ndarray, severities: np.ndarray,
                 cow_ids: np.ndarray) -> dict:
    """Induced clips and cows misclassified at 0.5, per lameness score.

    A cow counts with the mean probability of its clips with that score, as in the cow-level AUC.

    Args:
        probs (dict): {classifier: probability per clip}
        labels (np.ndarray): 1 = lame, per clip
        sources (np.ndarray): clinical or induced, per clip
        severities (np.ndarray): lameness score of the induced clips
        cow_ids (np.ndarray): cow of each clip

    Returns:
        dict: {(score, classifier): (wrong clips, clips, wrong cows, cows)}
    """
    results = {}
    print("== induced severity at 0.5")
    for severity in SEVERITIES:
        clip_indices = np.flatnonzero((sources == "induced") & (severities == severity))
        clips_of_cow = defaultdict(list)
        for index in clip_indices:
            clips_of_cow[cow_ids[index]].append(index)

        for classifier in probs:
            wrong_clips = int(sum((probs[classifier][index] >= .5) != labels[index] for index in clip_indices))
            wrong_cows = int(sum((np.mean(probs[classifier][indices]) >= .5) != (severity != "0")
                                 for indices in clips_of_cow.values()))
            results[severity, classifier] = (wrong_clips, len(clip_indices), wrong_cows, len(clips_of_cow))

        parts = []
        for classifier in probs:
            wrong_clips, num_clips, wrong_cows, num_cows = results[severity, classifier]
            parts.append(f"{classifier} {wrong_clips}/{num_clips} clips, {wrong_cows}/{num_cows} cows")
        print(f"  severity {severity}: " + "; ".join(parts))
    return results


def complete_table(compare: dict) -> list[str]:
    """LaTeX table of AUC and accuracy on the complete test set (tab:disc-complete), from compare.json."""
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{The three classifiers on the complete test set (824 clips, 14 cows). AUC at clip level with a 95\,\% interval from resampling cows, at video level (mean probability per source video and label, 427 units) and at cow level (mean per cow and label, 27 units). Accuracy at the default threshold of 0.5 (with interval), at the threshold with the best balanced accuracy on the validation predictions, and at the best threshold on the test set itself, which has seen the test labels and is an upper bound. The final BiLSTM was trained on the training and the validation data, so its threshold can only be found on the test set (--). The CNN is a retrained copy of the TrainC model of Section~\ref{sec:cnn-results}; the copy there scored an accuracy of 0.675.}",
        r"\label{tab:disc-complete}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{AUC} & \multicolumn{5}{c}{Accuracy} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-9}",
        r"Classifier & Clip (95\,\% CI) & Video & Cow & At 0.5 (95\,\% CI) & Val.\ threshold & At it & Test-optimal threshold & At it \\",
        r"\midrule",
    ]
    for classifier in CLASSIFIERS:
        result = compare[NAMES[classifier]]
        thresholds = result["thresholds"]
        auc_lo, auc_hi = result["auc_clip_ci"].strip("[]").split(", ")
        accuracy_lo, accuracy_hi = result["acc05_ci"].strip("[]").split(", ")

        if classifier == "DINO":
            name = r"DINO (\texttt{cd\_advframe\_video01})"
        else:
            name = classifier
        # no validation threshold for the BiLSTM
        if "val" in thresholds:
            validation = f"{thresholds['val']['t']:.3f} & {thresholds['val']['acc']:.3f}"
        else:
            validation = "-- & --"

        lines.append(f"{name} & {result['auc_clip']:.3f} ({auc_lo}--{auc_hi}) & {result['auc_video']:.3f} & "
                     f"{result['auc_cow']:.3f} & {thresholds['0.5']['acc']:.3f} ({accuracy_lo}--{accuracy_hi}) & "
                     f"{validation} & {thresholds['test-opt']['t']:.3f} & {thresholds['test-opt']['acc']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return lines


def source_table(source_results: dict) -> list[str]:
    """LaTeX table of the results per source (tab:disc-source)."""
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Results per source on the complete test set: clip AUC, accuracy at 0.5 and the median probability of lameness that the classifier gave to the control and to the lame clips. Clinical: 592 clips (317 control, 275 lame); induced: 232 clips (115 control, 117 lame).}",
        r"\label{tab:disc-source}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Clinical} & \multicolumn{3}{c}{Induced} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Classifier & AUC & Accuracy & Median P (control / lame) & AUC & Accuracy & Median P (control / lame) \\",
        r"\midrule",
    ]
    for classifier in CLASSIFIERS:
        clinical = source_results[classifier, "clinical"]
        induced = source_results[classifier, "induced"]
        lines.append(f"{classifier} & {clinical['auc']:.3f} & {clinical['acc']:.3f} & "
                     f"{clinical['med0']:.2f} / {clinical['med1']:.2f} & {induced['auc']:.3f} & "
                     f"{induced['acc']:.3f} & {induced['med0']:.2f} / {induced['med1']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return lines


def severity_table(severity_results: dict) -> list[str]:
    """LaTeX table of the induced clips by lameness score (tab:disc-severity)."""
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Induced test clips by lameness score, misclassified at the threshold of 0.5. Score 0 is the control, score 1 is mild lameness. Cows: the clips of one cow with one score averaged, as in the cow-level AUC. The test set has no clip with score 4.}",
        r"\label{tab:disc-severity}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{Misclassified clips (cows)} \\",
        r"\cmidrule(lr){4-6}",
        r"Score & Clips & Cows & DINO & CNN & BiLSTM \\",
        r"\midrule",
    ]
    for severity in SEVERITIES:
        _, num_clips, _, num_cows = severity_results[severity, "DINO"]
        cells = []
        for classifier in CLASSIFIERS:
            wrong_clips, _, wrong_cows, _ = severity_results[severity, classifier]
            cells.append(f"{wrong_clips} ({wrong_cows})")
        lines.append(f"{SEVERITY_LABELS[severity]} & {num_clips} & {num_cows} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return lines


if __name__ == "__main__":
    with open(R / "logs/discussion/compare.json") as file:
        compare = json.load(file)

    # predictions of the three classifiers, by clip
    rows = {}
    for classifier, prefix in F.items():
        with open(R / f"runs/predictions/{prefix}_test_classified.csv") as file:
            rows[classifier] = {row["clip"]: row for row in csv.DictReader(file)}
    clips = sorted(rows["DINO"])
    assert all(set(rows[classifier]) == set(clips) for classifier in rows)

    # labels and metadata from the DINO file (the same clips in all three)
    dino = rows["DINO"]
    labels = np.array([dino[clip]["label"] == "lame" for clip in clips], int)
    probs = {classifier: np.array([float(rows[classifier][clip]["p_lame"]) for clip in clips]) for classifier in rows}
    sources = np.array([dino[clip]["source"] for clip in clips])
    severities = np.array([dino[clip]["severity"] for clip in clips])
    cow_ids = np.array([dino[clip]["cow_id"] for clip in clips])

    draws = cow_bootstrap_draws(cow_ids, labels)
    paired = paired_differences(probs, labels, draws)
    source_results = per_source(probs, labels, sources)
    severity_results = per_severity(probs, labels, sources, severities, cow_ids)

    lines = complete_table(compare) + source_table(source_results) + severity_table(severity_results)
    (R / "logs/discussion/discussion_tables.tex").write_text("\n".join(lines) + "\n")

    paired_json = []
    for first, second, metric, difference, lo, hi in paired:
        paired_json.append(dict(a=first, b=second, metric=metric, diff=difference, lo=lo, hi=hi))
    with open(R / "logs/discussion/discussion_paired.json", "w") as file:
        json.dump(dict(paired=paired_json), file, indent=1)
    print("-> logs/discussion/discussion_tables.tex")
