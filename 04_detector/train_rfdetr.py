"""Fine-tunes RF-DETR on the cow frames from detector_data.py (single class "cow").

    ../.venv-rfdetr/bin/python train_rfdetr.py [--model large] [--epochs 30] [--batch auto] [--out NAME]
    ../.venv-rfdetr/bin/python train_rfdetr.py --resume ../runs/rfdetr/NAME/checkpoint.pth ...

Uses its own venv (../.venv-rfdetr: rfdetr[train,loggers], torch 2.14 cu130) so Ultralytics' env is
untouched. Output (checkpoints, TensorBoard logs, test metrics) goes to ../runs/rfdetr/NAME/.
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(a):
    import rfdetr
    cls = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium,
           "large": rfdetr.RFDETRLarge}[a.model]
    model = cls()
    out = ROOT / "runs" / "rfdetr" / (a.out or a.model)
    model.train(dataset_dir=str(a.data), output_dir=str(out), epochs=a.epochs,
                batch_size=a.batch if a.batch == "auto" else int(a.batch), grad_accum_steps=a.accum,
                num_workers=a.workers, early_stopping=True, early_stopping_patience=a.patience,
                tensorboard=True, run_test=True, class_names=["cow"], device="cuda",
                progress_bar="tqdm", resume=a.resume, warmup_epochs=1.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="large", choices=["nano", "small", "medium", "large"])
    ap.add_argument("--data", default=str(ROOT / "detector_data" / "coco"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", default="auto")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--resume")
    ap.add_argument("--out")
    main(ap.parse_args())
