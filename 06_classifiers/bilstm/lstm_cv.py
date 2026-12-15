"""Bidirectional LSTM lame-vs-sound classifier on DLC pose tracks, with the protocol of 24 Nov 2026.

  python lstm_cv.py                 5-fold group CV over train + val (PRELIMINARY, the test split is never read)
  python lstm_cv.py --final         train on train + val with the SAME fixed settings, score the test split ONCE

Everything is fixed in advance and not tuned: 2-layer bidirectional LSTM, 64 hidden units, dropout 0.3,
Adam lr 1e-3, weight decay 1e-4, batch 64, 30 epochs (always the last epoch, no best-epoch picking),
seed 0, one random window per clip per epoch, clip score = mean over windows. Window length from the
pre-registered stride rule on TRAIN clips only. Folds are by cow (StratifiedGroupKFold, seed 0).
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gait_lib as G  # noqa: E402
from baseline_metadata import cow_bootstrap, metrics  # noqa: E402


class Net(nn.Module):
    def __init__(self, d_in, hidden=64, layers=2, drop=0.3):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, layers, batch_first=True, bidirectional=True,
                            dropout=drop if layers > 1 else 0.0)
        self.drop, self.fc = nn.Dropout(drop), nn.Linear(2 * hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (torch.arange(out.size(1), device=out.device)[None] < lengths[:, None]).float()
        pooled = (out * mask[:, :, None]).sum(1) / lengths[:, None].float()
        return self.fc(self.drop(pooled)).squeeze(1)


def standardiser(clips):
    allf = np.concatenate([c["x"] for c in clips])
    return allf.mean(0), allf.std(0) + 1e-6


def pad_batch(arrs, W, dev):
    x = np.zeros((len(arrs), W, arrs[0].shape[1]), np.float32)
    ln = np.zeros(len(arrs), np.int64)
    for i, a in enumerate(arrs):
        x[i, :len(a)], ln[i] = a, len(a)
    return torch.from_numpy(x).to(dev), torch.from_numpy(ln).to(dev)


def train_model(train_clips, W, a, dev, log=None):
    mu, sd = standardiser(train_clips)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = Net(G.D_FEATS, a.hidden, a.layers, a.dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    lossf = nn.BCEWithLogitsLoss()
    xs = [(c["x"] - mu) / sd for c in train_clips]
    ys = np.array([c["y"] for c in train_clips], np.float32)
    for ep in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(len(xs))
        total = 0.0
        for b in range(0, len(order), a.batch):
            ids = order[b:b + a.batch]
            wins = []
            for i in ids:
                T = len(xs[i])
                s = int(rng.integers(0, T - W + 1)) if T > W else 0
                wins.append(xs[i][s:s + W])
            x, ln = pad_batch(wins, W, dev)
            y = torch.from_numpy(ys[ids]).to(dev)
            loss = lossf(model(x, ln), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(ids)
        if log:
            log(ep, total / len(xs), model, mu, sd)
    return model, mu, sd


@torch.no_grad()
def clip_scores(model, mu, sd, clips, W, dev, batch=128):
    """Mean sigmoid over windows of length W with stride W/2 (short clips: one padded window)."""
    model.eval()
    wins, owner = [], []
    for ci, c in enumerate(clips):
        x = (c["x"] - mu) / sd
        T = len(x)
        starts = [0] if T <= W else sorted(set(list(range(0, T - W + 1, max(W // 2, 1))) + [T - W]))
        for s in starts:
            wins.append(x[s:s + W])
            owner.append(ci)
    probs = np.zeros(len(wins))
    for b in range(0, len(wins), batch):
        x, ln = pad_batch(wins[b:b + batch], W, dev)
        probs[b:b + batch] = torch.sigmoid(model(x, ln)).cpu().numpy()
    out = pd.Series(probs).groupby(np.array(owner)).mean()
    return out.reindex(range(len(clips))).values


def summary_features(c):
    x = c["x"]
    return np.concatenate([x[:, :36].mean(0), x[:, :36].std(0), x[:, 54:].std(0)])


def report(df, title):
    r = metrics(df["y"].values, df["p"].values)
    (bl, bh), (al, ah) = cow_bootstrap(df)
    print(f"\n{title}")
    print(f"  balanced accuracy {r['bal_acc']:.3f} (95% CI by cow {bl:.3f}-{bh:.3f}) | sensitivity {r['sens']:.3f} | "
          f"specificity {r['spec']:.3f} | AUROC {r['auroc']:.3f} ({al:.3f}-{ah:.3f}) | clips {len(df)}, cows {df['cow_id'].nunique()}")
    return r


def subgroups(df, meta_cols):
    for col in meta_cols:
        out = {}
        for k, g in df.groupby(col):
            if g["y"].nunique() == 2:
                out[k] = f"{metrics(g['y'].values, g['p'].values)['bal_acc']:.3f} (n={len(g)})"
        print(f"  by {col}: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=r"C:\Users\isaac\Downloads\pose_keypoints_dlc.zip")
    ap.add_argument("--out", default=r"C:\tleap\lstm_runs")
    ap.add_argument("--window", type=int, default=None, help="default: pre-registered stride rule on train clips")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final", action="store_true", help="score the test split ONCE (refuses a second time)")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only this many clips")
    ap.add_argument("--drop-multi", action="store_true", help="sensitivity (decision 3): drop clips with multi_cow_frames > 0, CV only")
    ap.add_argument("--static-only", action="store_true", help="decision 2: static-camera clips only, CV only")
    ap.add_argument("--side-only", action="store_true", help="2 Dec 2026 variant 1 (pre-set, added after the test result was known): side-view clips only, for training AND scoring; CV only; each cow keeps its fold from the main run")
    ap.add_argument("--side-static", action="store_true", help="2 Dec 2026 variant 2 (pre-set, added after the test result was known): side-view AND static-camera clips only, for training AND scoring; CV only; each cow keeps its fold from the main run")
    a = ap.parse_args()

    if a.final and (a.drop_multi or a.static_only or a.side_only or a.side_static):
        sys.exit("Sensitivity variants are CV only; the test split is scored once, with the main model.")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "final_test_done.txt"
    if a.final and marker.exists():
        sys.exit(f"Test split already scored ({marker.read_text().strip()}). Refusing a second look.")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)

    z, members, meta = G.open_zip(a.zip)
    W = a.window
    if W is None:
        lags = G.train_stride_window(z, members, meta)["lag"].dropna()
        W = G.window_from_lags(lags)
        print(f"window from the stride rule: {W} frames (median stride {lags.median():.0f} frames, {len(lags)} clips)")
    use = ["train", "val", "test"] if a.final else ["train", "val"]
    m = meta[meta["split"].isin(use)].reset_index(drop=True)
    m_all = m.copy()   # before any variant filter: the main run's folds are defined on this set
    if a.drop_multi:
        m = m[m["multi_cow_frames"] == 0].reset_index(drop=True)
    if a.static_only:
        m = m[m["camera"] == "static"].reset_index(drop=True)
    if a.side_only:
        m = m[m["view"] == "side"].reset_index(drop=True)
    if a.side_static:
        m = m[(m["view"] == "side") & (m["camera"] == "static")].reset_index(drop=True)
    if a.drop_multi or a.static_only or a.side_only or a.side_static:
        print(f"variant: drop_multi={a.drop_multi} static_only={a.static_only} side_only={a.side_only} side_static={a.side_static} -> {len(m)} clips, {m['cow_id'].nunique()} cows")
    if a.limit:
        m = m.sample(a.limit, random_state=0).reset_index(drop=True)
    t0 = time.time()
    clips = []
    for r in m.itertuples():
        x, _ = G.preprocess(G.load_track(z, members, r.clip), r.view)
        clips.append({"x": x, "y": int(r.label == "lame"), "cow_id": r.cow_id, "split": r.split,
                      "source": r.source, "camera": r.camera, "view": r.view})
    print(f"loaded and preprocessed {len(clips)} clips in {time.time() - t0:.0f}s | splits {m['split'].value_counts().to_dict()}")
    cols = ["source", "camera", "view"]

    def mk_df(sub, p):
        return pd.DataFrame({"cow_id": [c["cow_id"] for c in sub], "y": [c["y"] for c in sub], "p": p,
                             **{k: [c[k] for c in sub] for k in cols}})

    if a.final:
        tr = [c for c in clips if c["split"] in ("train", "val")]
        te = [c for c in clips if c["split"] == "test"]
        print(f"FINAL: train on {len(tr)} clips ({len({c['cow_id'] for c in tr})} cows), score {len(te)} test clips once")
        model, mu, sd = train_model(tr, W, a, dev, log=lambda ep, l, *_: print(f"  epoch {ep:2d} loss {l:.4f}") if ep % 5 == 0 else None)
        df = mk_df(te, clip_scores(model, mu, sd, te, W, dev))
        report(df, "TEST (14 cows, scored once): LSTM")
        subgroups(df, cols)
        pc = df.assign(ok=((df["p"] >= .5).astype(int) == df["y"])).groupby("cow_id")["ok"].agg(["mean", "count"])
        print("  per-cow clip accuracy: median %.2f, min %.2f, max %.2f (cows %d)" % (pc["mean"].median(), pc["mean"].min(), pc["mean"].max(), len(pc)))
        df.to_csv(out / "final_test_predictions.csv", index=False)
        marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        print("\nTest split scored. It cannot be scored again from this folder.")
        return

    y = np.array([c["y"] for c in clips])
    g = np.array([c["cow_id"] for c in clips])
    if a.side_only or a.side_static:
        # inherit the main run's cow-to-fold assignment (computed on ALL train + val clips), so the comparison with
        # the main model differs only in the data, not in the split
        ya, ga = (m_all["label"] == "lame").astype(int).values, m_all["cow_id"].values
        cow_fold = {}
        for k, (_, te_all) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(ya)), ya, ga)):
            for c in set(ga[te_all]):
                cow_fold[c] = k
        fold_of = np.array([cow_fold[c] for c in g])
        folds = [(np.where(fold_of != k)[0], np.where(fold_of == k)[0]) for k in range(5)]
    else:
        folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, g))
    for tr, te in folds:
        assert not set(g[tr]) & set(g[te]), "cow in both parts of a fold"
    print("folds (cows):", [len(set(g[te])) for _, te in folds])

    p_lstm, p_sum = np.zeros(len(clips)), np.zeros(len(clips))
    for k, (tr, te) in enumerate(folds, 1):
        trc, tec = [clips[i] for i in tr], [clips[i] for i in te]
        diag = {}
        tm = {"diag": 0.0}   # timing only: seconds spent on the diagnostic scoring inside training

        def log(ep, loss, model, mu, sd):
            if ep % 5 == 0 or ep == a.epochs:
                t_d = time.time()
                s = clip_scores(model, mu, sd, tec, W, dev)
                tm["diag"] += time.time() - t_d
                diag[ep] = metrics(np.array([c["y"] for c in tec]), s)["bal_acc"]
                print(f"  fold {k} epoch {ep:2d} loss {loss:.4f} | held-out-cows balanced acc {diag[ep]:.3f} (diagnostic only)")
        t_tr = time.time()
        model, mu, sd = train_model(trc, W, a, dev, log=log)
        t_train = time.time() - t_tr - tm["diag"]                    # training only, diagnostic scoring removed
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_sc = time.time()
        p_lstm[te] = clip_scores(model, mu, sd, tec, W, dev)         # always the LAST epoch
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_score = time.time() - t_sc
        print(f"  TIMING fold {k}: train {t_train:.0f}s for {a.epochs} epochs ({len(trc)} clips) | score {len(tec)} held-out clips in {t_score:.1f}s ({1000 * t_score / len(tec):.1f} ms per clip)")
        sm = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, C=0.1))
        sm.fit(np.stack([summary_features(c) for c in trc]), y[tr])
        p_sum[te] = sm.predict_proba(np.stack([summary_features(c) for c in tec]))[:, 1]

    print("\n=== RESULTS: 5-fold group CV over train + val (59 cows), preliminary, test split not read ===")
    dl, ds = mk_df(clips, p_lstm), mk_df(clips, p_sum)
    report(ds, "Baseline: logistic regression on clip summary statistics of the pose (posture and spread)")
    report(dl, "LSTM (last epoch, fixed settings)")
    print("\nLSTM subgroups (balanced accuracy, out-of-fold):")
    subgroups(dl, cols)
    print("\nSummary-statistics baseline subgroups:")
    subgroups(ds, cols)
    dl.to_csv(out / "cv_oof_lstm.csv", index=False)
    ds.to_csv(out / "cv_oof_summary.csv", index=False)
    print("\nChance with noise ceiling: metadata-only baselines gave 0.49-0.52 (CIs up to 0.54).")
    print("wrote", out / "cv_oof_lstm.csv")


if __name__ == "__main__":
    main()
