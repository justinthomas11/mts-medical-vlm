"""
Per-finding evidence from the image encoder and the IU retrieval index (DR-050), fitted on IU TRAIN only.

  image: per-finding L2 logistic regression on standardised frozen RAD-DINO pooled features; C per finding from
         {0.01, 0.05, 0.2, 1} by 5-fold CV AUROC on train (seed 42)
  retr:  share of the 10 most similar IU train images (cosine) whose reference has the finding

Works on any features dir written by src/pipeline/extract_features.py --only raddino: the local IU cache
(train/val/test rows) or, on Kaggle with MTS_EXTERNAL_COHORT set, IU train + the external cohort as "test".
The fitted verifier stays in the (git-ignored) features dir; it is refitted wherever this runs.

Usage: python src/pipeline/claim_evidence.py --features-dir results/features --out-dir results/claims --splits val test
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json

import numpy as np
import pandas as pd

from src.uncertainty.claim_verification import FINDINGS

C_GRID = (0.01, 0.05, 0.2, 1.0)
K_NEIGHBOURS = 10


def fit_verifier(X: np.ndarray, Y: pd.DataFrame, seed: int = 42):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score

    mean, scale = X.mean(0), X.std(0) + 1e-8
    Z = (X - mean) / scale
    models, report = {}, {}
    for f in FINDINGS:
        y = Y[f].to_numpy()
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        aucs = {}
        for C in C_GRID:
            p = cross_val_predict(LogisticRegression(C=C, max_iter=3000), Z, y, cv=cv, method="predict_proba")[:, 1]
            aucs[C] = roc_auc_score(y, p)
        best = max(C_GRID, key=lambda c: (aucs[c], -c))
        models[f] = LogisticRegression(C=best, max_iter=3000).fit(Z, y)
        report[f] = {"C": best, "train_cv_auroc": float(aucs[best]), "train_positives": int(y.sum())}
    return (mean, scale, models), report


def image_scores(verifier, X: np.ndarray) -> pd.DataFrame:
    mean, scale, models = verifier
    Z = (X - mean) / scale
    return pd.DataFrame({f"img_{f}": models[f].predict_proba(Z)[:, 1] for f in FINDINGS})


def retrieval_scores(X_query: np.ndarray, X_train: np.ndarray, Y_train: pd.DataFrame, k: int = K_NEIGHBOURS):
    q = X_query / np.linalg.norm(X_query, axis=1, keepdims=True)
    t = X_train / np.linalg.norm(X_train, axis=1, keepdims=True)
    nn = np.argsort(-(q @ t.T), axis=1)[:, :k]
    return pd.DataFrame({f"retr_{f}": Y_train[f].to_numpy()[nn].mean(1) for f in FINDINGS})


def main():
    from src.pipeline.common import load_configs, path

    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    args = ap.parse_args()
    dcfg, ecfg = load_configs()
    fdir, out = Path(args.features_dir), path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(fdir / "feature_index.csv")
    X = np.load(fdir / "raddino_pooled.npy").astype(np.float64)
    assert len(idx) == len(X)
    ref = pd.read_csv(path(ecfg["paths"]["reference_labels_csv"])).set_index("uid")
    tr = (idx["split"] == "train").to_numpy()
    Y_tr = ref.loc[idx.loc[tr, "uid"], FINDINGS].reset_index(drop=True)
    verifier, report = fit_verifier(X[tr], Y_tr, seed=dcfg["project"]["seed"])
    print(json.dumps(report, indent=1))
    for split in args.splits:
        m = (idx["split"] == split).to_numpy()
        ev = pd.concat([idx.loc[m, ["uid"]].reset_index(drop=True), image_scores(verifier, X[m]),
                        retrieval_scores(X[m], X[tr], Y_tr)], axis=1)
        ev.to_csv(out / f"evidence_{split}.csv", index=False)
        print(f"{out / f'evidence_{split}.csv'}: {len(ev)} rows")
    (out / "verifier_fit.json").write_text(json.dumps({"n_train": int(tr.sum()), "k_neighbours": K_NEIGHBOURS,
                                                       "per_finding": report}, indent=2))


if __name__ == "__main__":
    main()
