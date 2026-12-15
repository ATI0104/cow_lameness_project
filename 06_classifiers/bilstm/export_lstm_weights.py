"""Train the FINAL BiLSTM (same fixed settings as lstm_cv.py --final) and SAVE its weights.

Why this exists: lstm_cv.py --final trained this model but never saved it (it only wrote predictions).
This script repeats that training on train + val, seed 0, 30 epochs, last epoch, and saves
state_dict + standardisation stats + window length. It does NOT read test labels and does NOT score
the test split, so the 'test scored once' protocol is untouched.

Needs pose_keypoints_dlc.zip and an environment with torch (a GPU is optional):
  python export_lstm_weights.py --zip pose_keypoints_dlc.zip
"""
import argparse, pathlib, sys, time
import numpy as np, torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gait_lib as G           # noqa: E402
import lstm_cv as L            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--zip", default="pose_keypoints_dlc.zip")
ap.add_argument("--out", default=str(HERE / "lstm_final.pt"))
ap.add_argument("--window", type=int, default=130, help="130 = value from the pre-registered stride rule (set in advance)")
a = ap.parse_args()
a.epochs, a.hidden, a.layers, a.dropout, a.lr, a.wd, a.batch, a.seed = 30, 64, 2, 0.3, 1e-3, 1e-4, 64, 0

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
z, members, meta = G.open_zip(a.zip)
m = meta[meta["split"].isin(["train", "val"])].reset_index(drop=True)   # test split never loaded
clips = [{"x": G.preprocess(G.load_track(z, members, r.clip), r.view)[0], "y": int(r.label == "lame")}
         for r in m.itertuples()]
print(f"training on {len(clips)} clips, device {dev}, window {a.window}")
t0 = time.time()
model, mu, sd = L.train_model(clips, a.window, a, dev,
                              log=lambda ep, l, *_: print(f"  epoch {ep:2d} loss {l:.4f}") if ep % 5 == 0 else None)
print(f"trained in {time.time() - t0:.0f}s")
torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "mu": mu, "sd": sd, "window": a.window, "d_in": G.D_FEATS,
            "hidden": a.hidden, "layers": a.layers, "dropout": a.dropout,
            "note": "BiLSTM on DLC pose tracks, trained on train+val (59 cows), seed 0, 30 epochs, last epoch"}, a.out)
print("saved", a.out)
