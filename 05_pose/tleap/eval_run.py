"""Evaluate a trained run per keypoint, per view and per camera, and draw overlays.

  python eval_run.py --run <run folder> --split val_sel      (diagnosis, as often as you like)
  python eval_run.py --run <run folder> --split val_other
  python eval_run.py --run <run folder> --split heldout --final   (ONCE per run folder)

The held-out split needs --final, uses best.pt only, and writes heldout_done.txt so a
second run is refused.
"""
import argparse
import datetime
import pathlib
import sys

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import tleap_lib as T  # noqa: E402
import tleap_seq as S  # noqa: E402

PAIRS = [("front_left_knee", "front_right_knee"), ("front_left_hoof", "front_right_hoof"),
         ("rear_left_knee", "rear_right_knee"), ("rear_left_hoof", "rear_right_hoof")]


def table(df, by):
    rows = []
    for key, g in df.groupby(by, dropna=False):
        s = T.summarize(g)
        rows.append({by: key, "n": s["n"], "px_mean": s["px"], "px_median": g["dist_px"].median(),
                     "norm_mean": s["norm"], "pck05": s["pck05"], "pck10": s["pck10"]})
    return pd.DataFrame(rows).round(3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--split", required=True, choices=["val_sel", "val_other", "heldout"])
    p.add_argument("--ckpt", default="best.pt")
    p.add_argument("--train-root", default=r"C:\tleap\raw\pose_v1")
    p.add_argument("--test-root", default=r"C:\tleap\raw_test\seed_400_test_not_for_train")
    p.add_argument("--repo", default=r"C:\tleap\repo")
    p.add_argument("--final", action="store_true", help="required for the held-out split")
    a = p.parse_args()

    run = pathlib.Path(a.run)
    if a.split == "heldout":
        marker = run / "heldout_done.txt"
        if not a.final:
            sys.exit("Held-out evaluation needs --final (it may be run once per run folder).")
        if a.ckpt != "best.pt":
            sys.exit("Held-out evaluation must use best.pt, the epoch chosen on validation.")
        if marker.exists():
            sys.exit(f"Held-out already evaluated for this run ({marker.read_text().strip()}). Refusing.")

    ck = torch.load(run / a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["args"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if a.split == "heldout":
        meta = pd.read_csv(pathlib.Path(a.test_root) / "metadata.csv")
        records = T.make_records(a.test_root, meta)
    else:
        records = T.build_splits(a.train_root, a.test_root)[a.split]
    if not records:
        sys.exit(f"Split {a.split} is empty, nothing to evaluate.")
    seq = cfg.get("seq", 1)
    if seq > 1:
        real, rep = S.attach_sequences(records, cfg["cache"], seq, cfg["stride"])
        print(f"sequence model: {real} samples with real earlier frames, {rep} repeat the labelled frame")
        ds = S.CowSeqDataset(records, seq, cfg["size"], cfg["sigma"], crop=cfg.get("crop", False),
                             margin=cfg.get("margin", 1.25))
    else:
        ds = T.CowPoseDataset(records, cfg["size"], cfg["sigma"], crop=cfg.get("crop", False),
                              margin=cfg.get("margin", 1.25))
    print(f"split {a.split}: {len(ds)} images, checkpoint {a.ckpt} (epoch {ck['epoch']})")

    model = T.load_tleap_class(a.repo)(in_channels=3, out_channels=T.K, depth=cfg["depth"],
                                       seq_length=seq).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    N = len(ds)
    pred = np.zeros((N, T.K, 2))
    gt = np.zeros((N, T.K, 2))
    vis = np.zeros((N, T.K), bool)
    diag = np.zeros(N)
    loader = torch.utils.data.DataLoader(ds, batch_size=8 if seq == 1 else 4, shuffle=False)
    with torch.no_grad():
        for b in loader:
            out = model(b["image"].to(dev)).float().cpu()
            flat = out.flatten(2).argmax(-1)
            xy = torch.stack([(flat % ds.size).float(), (flat // ds.size).float()], -1)
            xy = xy / b["scale"].view(-1, 1, 1) + b["origin"].view(-1, 1, 2)
            ids = b["idx"].numpy()
            pred[ids], gt[ids] = xy.numpy(), b["xy_orig"].numpy()
            vis[ids], diag[ids] = b["vis"].numpy() > 0, b["diag"].numpy()

    dist = np.linalg.norm(pred - gt, axis=-1)
    rows = []
    for i, r in enumerate(records):
        for k in range(T.K):
            if vis[i, k]:
                rows.append({"file": r["file"], "view": r.get("view"), "camera": r.get("camera"),
                             "source": r.get("source"), "kp": T.NAMES[k], "dist_px": dist[i, k],
                             "norm": dist[i, k] / diag[i]})
    df = pd.DataFrame(rows)

    s = T.summarize(df)
    print("\nOVERALL", {k: round(v, 4) for k, v in s.items()}, "| median norm", round(df["norm"].median(), 4))
    for by in ["kp", "view", "camera", "source"]:
        t = table(df, by)
        print(f"\nBY {by.upper()}\n", t.sort_values("norm_mean").to_string(index=False))
        t.to_csv(run / f"eval_{a.split}_by_{by}.csv", index=False)

    # Left/right confusion: prediction closer to the opposite limb's true point than to its own
    idx = {n: i for i, n in enumerate(T.NAMES)}
    swaps = []
    for left, right in PAIRS:
        l, r_ = idx[left], idx[right]
        for i in range(N):
            if vis[i, l] and vis[i, r_]:
                for own, other in ((l, r_), (r_, l)):
                    d_own = np.linalg.norm(pred[i, own] - gt[i, own])
                    d_oth = np.linalg.norm(pred[i, own] - gt[i, other])
                    swaps.append({"pair": f"{left}/{right}", "view": records[i].get("view"),
                                  "swapped": bool(d_oth < d_own)})
    if swaps:
        sw = pd.DataFrame(swaps)
        print("\nLEFT/RIGHT SWAP RATE (prediction nearer the opposite limb's true point)")
        print(sw.groupby("pair")["swapped"].agg(["mean", "count"]).round(3).to_string())
        print(sw.groupby("view", dropna=False)["swapped"].agg(["mean", "count"]).round(3).to_string())

    df.to_csv(run / f"eval_{a.split}_per_keypoint.csv", index=False)
    odir = run / f"overlays_{a.split}"
    odir.mkdir(exist_ok=True)
    for i, r in enumerate(records):
        img = cv2.imread(str(r["img"]))
        th = max(2, img.shape[1] // 250)
        for k in range(T.K):
            if vis[i, k]:
                g, q = tuple(int(v) for v in gt[i, k]), tuple(int(v) for v in pred[i, k])
                cv2.line(img, g, q, (0, 255, 255), th)
                cv2.circle(img, g, 3 * th, (0, 200, 0), -1)   # green = your label
                cv2.circle(img, q, 3 * th, (0, 0, 255), -1)   # red = model
        cv2.imwrite(str(odir / (r["stem"] + ".jpg")), img)
    print(f"\nWrote tables and overlays (green = your label, red = prediction) to {run}")

    if a.split == "heldout":
        (run / "heldout_done.txt").write_text(
            f"{datetime.datetime.now().isoformat(timespec='seconds')} checkpoint epoch {ck['epoch']}")
        print("Held-out evaluation recorded. It cannot be run again for this run folder.")


if __name__ == "__main__":
    main()
