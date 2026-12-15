"""
Per-clip predictions of three fine-tuned DINO models as plain CSVs: clip, p_lame, confidence.

    python export_predictions.py   (from the project folder) -> runs/predictions/<model>_<split>.csv

p_lame is the model's clip probability (mean over the clip's windows, as in the report's tables); confidence
is the probability of the predicted class at the 0.5 cutoff, max(p_lame, 1 - p_lame) (0.5 = undecided,
1 = certain). Test = the runs' final test predictions, val = the output of split_predict.py.
"""

import csv
from pathlib import Path

FT = Path("runs/lameness_ft")
OUT = Path("runs/predictions")

# model name: (run folder, test predictions)
M = {
    "baseline": ("dinov3_ft4_720", "test_clips.csv"),
    "center_delta": ("dinov3_ft4_720_center_delta", "test_clips.csv"),
    "advframe_video01": ("dinov3_ft4_720_advframe_video01", "test_clips_metacentrum.csv"),
}


def export(source: Path, destination: Path) -> int:
    """Writes clip, p_lame and confidence of a run's prediction CSV.

    Args:
        source (Path): prediction CSV of the run (columns clip, prob, ...)
        destination (Path): output CSV

    Returns:
        int: number of clips
    """
    with open(source) as file:
        rows = list(csv.DictReader(file))

    with open(destination, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["clip", "p_lame", "confidence"])
        for row in rows:
            prob = float(row["prob"])
            writer.writerow([row["clip"], f"{prob:.4f}", f"{max(prob, 1 - prob):.4f}"])

    return len(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)

    for name, (run, test_file) in M.items():
        sources = [("test", FT / run / test_file)]
        # the validation predictions of the latest epoch, if split_predict.py was run
        val_files = sorted((FT / run).glob("val_clips_ep*.csv"))
        if val_files:
            sources.append(("val", val_files[-1]))

        for split, source in sources:
            num_clips = export(source, OUT / f"{name}_{split}.csv")
            print(f"{name}_{split}.csv: {num_clips} clips from {source}")
