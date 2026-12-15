"""Train temporal T-LEAP (seq_length>1, 3D convolutions) on the cow keypoint data.

Never touches the held-out images. Epoch is selected on val_sel only
(lowest mean normalised error), see claude/pose-evaluation-protocol.md.
"""
import argparse
import json
import pathlib
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import tleap_lib as T  # noqa: E402
import tleap_seq as S  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-root", default=r"C:\tleap\raw\pose_v1")
    p.add_argument("--test-root", default=r"C:\tleap\raw_test\seed_400_test_not_for_train",
                   help="only metadata.csv is read, to know which cows are held out")
    p.add_argument("--repo", default=r"C:\tleap\repo")
    p.add_argument("--out", default=None)
    p.add_argument("--size", type=int, default=256, help="network input size, divisible by 8")
    p.add_argument("--sigma", type=float, default=6.0, help="heatmap sigma in input pixels")
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-step", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--flip", action="store_true",
                   help="random horizontal flip with left/right keypoint swap (training only)")
    p.add_argument("--no-crop", dest="crop", action="store_false",
                   help="use the full frame instead of the cow crop (crop is the default here)")
    p.add_argument("--accum", type=int, default=2,
                   help="gradient accumulation: batch-size x accum = 8 matches the static runs (4 x 2)")
    p.add_argument("--seq", type=int, default=3, help="frames per sample (>= 2)")
    p.add_argument("--stride", type=int, default=2, help="clip frames between consecutive sequence frames")
    p.add_argument("--cache", default=r"C:\tleap\seqcache", help="earlier frames, made by prep_frames.py")
    p.add_argument("--margin", type=float, default=1.25, help="crop side = longer box side x margin")
    p.add_argument("--amp", action="store_true", help="mixed precision, use if out of GPU memory")
    p.add_argument("--smoke", action="store_true", help="tiny quick run to test the pipeline")
    args = p.parse_args()
    assert args.size % 8 == 0 and args.seq >= 2

    out = pathlib.Path(args.out or rf"C:\tleap\runs\seq{args.seq}x{args.stride}_d{args.depth}_s{args.size}_seed{args.seed}"
                       + ("_crop" if args.crop else "") + ("_flip" if args.flip else ""))
    if args.smoke:
        out = out.parent / (out.name + "_smoke")
        args.epochs = 2
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

    splits = T.build_splits(args.train_root, args.test_root)
    if args.smoke:
        splits = {k: v[:16] if k == "train" else v[:8] for k, v in splits.items()}
    print({k: len(v) for k, v in splits.items()})
    for k, v in splits.items():
        real, rep = S.attach_sequences(v, args.cache, args.seq, args.stride)
        print(f"{k}: {real} samples with real earlier frames, {rep} repeat the labelled frame (no history)")

    train_ds = S.CowSeqDataset(splits["train"], args.seq, args.size, args.sigma, train=True, seed=args.seed,
                                flip=args.flip, crop=args.crop, margin=args.margin)
    val_sel = S.CowSeqDataset(splits["val_sel"], args.seq, args.size, args.sigma, crop=args.crop, margin=args.margin)
    val_oth = S.CowSeqDataset(splits["val_other"], args.seq, args.size, args.sigma, crop=args.crop, margin=args.margin)
    if args.crop:
        eval_like = T.CowPoseDataset(splits["train"], args.size, args.sigma, crop=True, margin=args.margin)
        print("share of labelled keypoints inside the crop: train {:.3f} | val_sel {:.3f}".format(
            T.crop_coverage(eval_like), T.crop_coverage(val_sel)))

    # Look at these two pictures before trusting any number
    S.save_seq_check_image(train_ds, out / "check_train.png")
    S.save_seq_check_image(val_sel, out / "check_val.png")
    print("saved", out / "check_train.png", "and", out / "check_val.png")

    loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                         drop_last=True, num_workers=0)
    TLEAP = T.load_tleap_class(args.repo)
    model = TLEAP(in_channels=3, out_channels=T.K, depth=args.depth, seq_length=args.seq).to(dev)
    print("parameters:", sum(p.numel() for p in model.parameters()))

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, amsgrad=True)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.lr_step, gamma=0.1)
    scaler = torch.amp.GradScaler(dev.type, enabled=args.amp)

    with open(out / "run_config.json", "w") as f:
        json.dump({**vars(args), "torch": torch.__version__, "cv2": cv2.__version__,
                   "numpy": np.__version__, "pandas": pd.__version__,
                   "n_train": len(train_ds), "n_val_sel": len(val_sel), "n_val_other": len(val_oth)},
                  f, indent=2)

    log, best = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total = 0.0
        opt.zero_grad(set_to_none=True)
        for n_b, b in enumerate(loader, 1):
            x, heat, mask = b["image"].to(dev), b["heat"].to(dev), b["mask"].to(dev)
            with torch.autocast(dev.type, enabled=args.amp):
                pred = model(x)
            # masked squared error: unlabelled keypoints (visibility 0) contribute nothing
            loss = (((pred.float() - heat) ** 2) * mask[:, :, None, None]).sum() / x.size(0)
            scaler.scale(loss / args.accum).backward()
            if n_b % args.accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            total += loss.item()
        sched.step()

        s_sel = T.summarize(T.predict(model, val_sel, dev, args.batch_size))
        s_oth = T.summarize(T.predict(model, val_oth, dev, args.batch_size))
        row = {"epoch": epoch, "train_loss": total / len(loader), "lr": opt.param_groups[0]["lr"],
               **{f"sel_{k}": v for k, v in s_sel.items()}, **{f"oth_{k}": v for k, v in s_oth.items()},
               "sec": time.time() - t0}
        log.append(row)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)

        flag = ""
        if s_sel["norm"] < best:
            best = s_sel["norm"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args),
                        "val_sel": s_sel}, out / "best.pt")
            flag = "  <- best"
        torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args)}, out / "last.pt")
        print(f"ep {epoch:3d} loss {row['train_loss']:8.2f} | val_sel err {s_sel['norm']:.4f} "
              f"px {s_sel['px']:6.1f} pck05 {s_sel['pck05']:.3f} pck10 {s_sel['pck10']:.3f} "
              f"(n={s_sel['n']}) | val_other err {s_oth['norm']:.4f} | {row['sec']:.0f}s{flag}")
        if epoch == 1 and dev.type == "cuda":
            print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

    print("done. best val_sel normalised error:", round(best, 4), "->", out / "best.pt")


if __name__ == "__main__":
    main()
