"""Isaac's BiLSTM (lstm_cv.py, unchanged) trained on a view/camera subset, then scored on ALL test clips.

2026-12-11 (user: "I got the original LSTM code from isaac. Rerun it with that"). Supersedes train_lstm_subset.py,
which re-implemented the training loop before lstm_cv.py was available.

Uses lstm_cv.train_model / clip_scores / report and gait_lib exactly as in `lstm_cv.py --final`: same fixed settings,
window from the pre-registered stride rule, train on train + val, last epoch. The only difference is the training
subset. lstm_cv.py itself refuses --final with --side-only / --side-static, because its 24 Nov protocol made those
variants CV-only; scoring them on the test split here is a deliberate, later extension (side -> front/back transfer).
Variant `all` repeats `--final` as a reproduction check against runs/predictions/bilstm_test_classified.csv.

  .venv-rfdetr/bin/python lstm/run_isaac_subset.py side
"""
import argparse, json, pathlib, sys
from argparse import Namespace
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import gait_lib as G       # noqa: E402
import lstm_cv as L        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("variant", choices=["all", "side", "side_static"])
ap.add_argument("--zip", default=str(ROOT / "pose_keypoints_dlc.zip"))
ap.add_argument("--out", default=str(ROOT / "runs/lstm"))
v = ap.parse_args()
a = Namespace(epochs=30, hidden=64, layers=2, dropout=0.3, lr=1e-3, wd=1e-4, batch=64, seed=0)   # lstm_cv defaults
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = pathlib.Path(v.out) / f"isaac_{v.variant}"
out.mkdir(parents=True, exist_ok=True)

z, members, meta = G.open_zip(v.zip)
lags = G.train_stride_window(z, members, meta)["lag"].dropna()
W = G.window_from_lags(lags)
print(f"window from the stride rule: {W} frames (median stride {lags.median():.0f}, {len(lags)} clips) | device {dev}")

m = meta[meta["split"].isin(["train", "val", "test"])].reset_index(drop=True)
clips = []
for r in m.itertuples():
    x, _ = G.preprocess(G.load_track(z, members, r.clip), r.view)
    clips.append({"x": x, "y": int(r.label == "lame"), "cow_id": r.cow_id, "split": r.split, "clip": r.clip,
                  "source": r.source, "camera": r.camera, "view": r.view})
keep = {"all": lambda c: True, "side": lambda c: c["view"] == "side",
        "side_static": lambda c: c["view"] == "side" and c["camera"] == "static"}[v.variant]
tr = [c for c in clips if c["split"] in ("train", "val") and keep(c)]
te = [c for c in clips if c["split"] == "test"]                       # every view and camera
print(f"{v.variant}: train on {len(tr)} clips ({len({c['cow_id'] for c in tr})} cows), score {len(te)} test clips")

model, mu, sd = L.train_model(tr, W, a, dev, log=lambda ep, l, *_: print(f"  epoch {ep:2d} loss {l:.4f}", flush=True)
                              if ep % 5 == 0 else None)
torch.save({"state_dict": {k: t.cpu() for k, t in model.state_dict().items()}, "mu": mu, "sd": sd, "window": W,
            "d_in": G.D_FEATS, "hidden": a.hidden, "layers": a.layers, "dropout": a.dropout,
            "note": f"lstm_cv.train_model, train+val {v.variant}, seed 0, 30 epochs, last epoch"}, out / "lstm_final.pt")
df = pd.DataFrame({k: [c[k] for c in te] for k in ["clip", "cow_id", "y", "source", "camera", "view"]})
df["p"] = L.clip_scores(model, mu, sd, te, W, dev)
df.to_csv(out / "test_predictions.csv", index=False)

res = {}
for name, s in [("all", df), ("side", df[df["view"] == "side"]), ("front_back", df[df["view"] == "front_back"]),
                ("side/static", df[(df["view"] == "side") & (df["camera"] == "static")]),
                ("side/handheld", df[(df["view"] == "side") & (df["camera"] == "handheld")]),
                ("front_back/static", df[(df["view"] == "front_back") & (df["camera"] == "static")]),
                ("front_back/handheld", df[(df["view"] == "front_back") & (df["camera"] == "handheld")])]:
    r = L.report(s.reset_index(drop=True), f"TEST {name}: Isaac's LSTM trained on {v.variant}")
    cow = s.groupby(["cow_id", "y"])["p"].mean().reset_index()
    res[name] = {"n": len(s), "auroc": round(float(r["auroc"]), 4), "bal_acc": round(float(r["bal_acc"]), 4),
                 "acc": round(float(((s["p"] >= .5).astype(int) == s["y"]).mean()), 4),
                 "sens": round(float(r["sens"]), 4), "spec": round(float(r["spec"]), 4),
                 "cow_auc": round(float(roc_auc_score(cow["y"], cow["p"])), 4)}
json.dump({"variant": v.variant, "window": W, "train_clips": len(tr), "test": res}, open(out / "metrics.json", "w"), indent=1)

if v.variant == "all":
    ref = pd.read_csv(ROOT / "runs/predictions/bilstm_test_classified.csv")[["clip", "p_lame"]].merge(df, on="clip")
    print(f"\nreproduction check vs Isaac's own test predictions ({len(ref)} clips): Pearson r "
          f"{np.corrcoef(ref['p_lame'], ref['p'])[0, 1]:.4f}, max |diff| {(ref['p_lame'] - ref['p']).abs().max():.4f}")
