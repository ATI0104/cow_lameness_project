"""Shortcut baselines: can the lame/sound label be predicted from clip METADATA alone (no pose, no video)?

If yes, any classifier on pose or pixels must beat THAT, not 50%.

Protocol (claude/classifier-evaluation-protocol.md, 24 Nov 2026):
  - train + val clips only (the test split is never read here)
  - 5-fold StratifiedGroupKFold by cow_id, seed 0: a cow is never in two folds
  - out-of-fold predictions pooled; balanced accuracy, sensitivity, specificity, AUROC
  - 95% intervals from resampling COWS (not clips), 1000 draws, seed 0

Needs scikit-learn:  pip install scikit-learn
"""
import argparse
import io
import zipfile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_SETS = {
    "A camera + view": (["camera", "view"], []),
    "B + clip length": (["camera", "view"], ["log_frames"]),
    "C all metadata": (["camera", "view", "source", "view_certain", "multi_cow"],
                       ["log_frames", "width", "height"]),
}


def make_model(kind, cat, num):
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat)]
                            + ([("n", StandardScaler(), num)] if num else []))
    if kind == "logistic":
        return make_pipeline(pre, LogisticRegression(class_weight="balanced", max_iter=1000))
    return make_pipeline(pre, HistGradientBoostingClassifier(
        class_weight="balanced", max_depth=3, max_iter=100, random_state=0))


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"bal_acc": balanced_accuracy_score(y, pred), "sens": tp / max(tp + fn, 1),
            "spec": tn / max(tn + fp, 1), "auroc": roc_auc_score(y, p) if len(set(y)) == 2 else np.nan}


def cow_bootstrap(df, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    by_cow = {c: g for c, g in df.groupby("cow_id")}
    cows = np.array(list(by_cow))
    ba, au = [], []
    for _ in range(n):
        s = pd.concat([by_cow[c] for c in rng.choice(cows, len(cows))])
        if s["y"].nunique() < 2:
            continue
        m = metrics(s["y"].values, s["p"].values)
        ba.append(m["bal_acc"])
        au.append(m["auroc"])
    return np.percentile(ba, [2.5, 97.5]), np.percentile(au, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=r"C:\Users\isaac\Downloads\pose_keypoints_dlc.zip")
    ap.add_argument("--member", default="pose_keypoints_dlc/metadata.csv")
    a = ap.parse_args()

    m = pd.read_csv(io.BytesIO(zipfile.ZipFile(a.zip).read(a.member)))
    m = m[m["split"].isin(["train", "val"])].reset_index(drop=True)   # test is never touched
    m["y"] = (m["label"] == "lame").astype(int)
    m["log_frames"] = np.log(m["frames"])
    m["multi_cow"] = (m["multi_cow_frames"] > 0).astype(str)
    m["view_certain"] = m["view_certain"].astype(str)
    print(f"train + val clips {len(m)} | cows {m['cow_id'].nunique()} | share lame {m['y'].mean():.3f}")

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(cv.split(m, m["y"], m["cow_id"]))
    for i, (tr, te) in enumerate(folds):
        assert not set(m.loc[tr, "cow_id"]) & set(m.loc[te, "cow_id"]), "cow in train and test fold"
    print("fold sizes (cows):", [m.loc[te, "cow_id"].nunique() for _, te in folds])
    print("\nMajority class: balanced accuracy 0.500, AUROC 0.500 by definition.\n")

    rows, oof_keep = [], {}
    for name, (cat, num) in FEATURE_SETS.items():
        for kind in ("logistic", "boosting"):
            p = np.zeros(len(m))
            per_fold = []
            for tr, te in folds:
                mdl = make_model(kind, cat, num).fit(m.loc[tr, cat + num], m.loc[tr, "y"])
                p[te] = mdl.predict_proba(m.loc[te, cat + num])[:, 1]
                per_fold.append(metrics(m.loc[te, "y"].values, p[te])["bal_acc"])
            d = m[["cow_id", "y"]].assign(p=p)
            r = metrics(d["y"].values, d["p"].values)
            (ba_lo, ba_hi), (au_lo, au_hi) = cow_bootstrap(d)
            rows.append({"features": name, "model": kind, "bal_acc": r["bal_acc"],
                         "bal_acc 95% CI": f"{ba_lo:.3f}-{ba_hi:.3f}", "sens": r["sens"], "spec": r["spec"],
                         "AUROC": r["auroc"], "AUROC 95% CI": f"{au_lo:.3f}-{au_hi:.3f}",
                         "fold bal_acc sd": float(np.std(per_fold))})
            oof_keep[(name, kind)] = p
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    best = max(rows, key=lambda r: r["bal_acc"])
    p = oof_keep[(best["features"], best["model"])]
    print(f"\nHighest metadata-only result: {best['features']} / {best['model']}, balanced accuracy {best['bal_acc']:.3f}")
    d = m.assign(p=p)
    print("\nBalanced accuracy of that model by subgroup (out-of-fold):")
    for col in ["source", "camera", "view"]:
        out = {k: round(metrics(g["y"].values, g["p"].values)["bal_acc"], 3) for k, g in d.groupby(col)
               if g["y"].nunique() == 2}
        print(f"  {col}: {out}")
    print("\nIf an interval for 'bal_acc' sits above 0.5, metadata alone carries label information and the "
          "pose or video classifier must beat that number.")


if __name__ == "__main__":
    main()
