"""
Clip predictions of a fine-tuned DINO run's best.pt on any split.

    python split_predict.py runs/lameness_ft/<name> [--split val] [--eval-batch N] [--views front_back]

Rebuilds the model from the arguments saved in best.pt and runs lameness_finetune.evaluate exactly as the
training job does at its end. Used for the validation predictions of the main model (its validation
threshold in compare.py) and for side-trained runs on the front/back test clips.
Writes RUN/<split>_clips_ep<E>.csv and the metrics in RUN/metrics_<split>_ep<E>.json. With --views only
the clips of those views are scored, and the file names get the views: RUN/<split>_<views>_clips_ep<E>.csv.
"""

import argparse
import csv
import json
import sys
import torch
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Cow Detection"))
import lameness_finetune as LF  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--split", default="val")
    parser.add_argument("--eval-batch", type=int)
    parser.add_argument("--views", nargs="+", choices=["side", "front_back"])
    cli = parser.parse_args()

    # the model and its settings come from the checkpoint
    run = Path(cli.run).resolve()
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    args = Namespace(**checkpoint["args"])
    # the crops path saved by a Metacentrum job is on its scratch disk, so the local one is used
    crops = ROOT / "lameness_crops" / f"s{args.size}"
    args.workers = 4
    if cli.eval_batch:
        args.eval_batch = cli.eval_batch

    model = LF.Model(args).to("cuda")
    model.load_state_dict(checkpoint["state"], strict=False)

    with open(crops / "metadata.csv") as file:
        rows = [row for row in csv.DictReader(file)
                if row["split"] == cli.split and (not cli.views or row["view"] in cli.views)]
    if cli.views:
        tag = cli.split + "_" + "+".join(cli.views)
    else:
        tag = cli.split

    preds = LF.evaluate(model, rows, crops, LF.clip_lengths(rows, crops), args, "cuda")
    epoch = checkpoint["epoch"]
    result = dict(epoch=epoch, split=cli.split, metrics=LF.summary(preds))
    (run / f"metrics_{tag}_ep{epoch}.json").write_text(json.dumps(result, indent=1))
    with open(run / f"{tag}_clips_ep{epoch}.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, list(preds[0]))
        writer.writeheader()
        writer.writerows(preds)

    metrics = result["metrics"]
    print(f"{run.name} epoch {epoch} {tag} ({len(rows)} clips): clip AUC {metrics['clip']['auc']:.4f}, "
          f"video {metrics['video']['auc']:.4f}, cow {metrics['cow']['auc']:.4f}", flush=True)
