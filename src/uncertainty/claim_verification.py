"""
Claim-level verification with conformal factuality (DR-050).

A claim is a finding (13 CheXbert observations, No Finding excluded) asserted by a greedy report. Each claim gets
evidence scores from the trust layers; a split-conformal threshold on the highest-scoring FALSE claim per report
(Mohri and Hashimoto, 2024) keeps claims so that P(a kept report contains a false claim) <= alpha.
"""

import math
from typing import Dict, List

import numpy as np
import pandas as pd

FINDINGS = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
            "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
            "Support Devices"]
SOURCES = ["agree", "image", "retr", "fused"]
ALPHAS = (0.1, 0.2, 0.3)


def build_claims(gen: pd.DataFrame, samples: pd.DataFrame, ref: pd.DataFrame, evidence: pd.DataFrame) -> pd.DataFrame:
    """One row per positive finding in a greedy report. gen/ref: uid + label columns; samples: uid, sample, labels;
    evidence: uid + img_<finding> + retr_<finding>."""
    g, r = gen.set_index("uid"), ref.set_index("uid")
    s = samples.groupby("uid")[FINDINGS].mean()
    e = evidence.set_index("uid")
    rows = []
    for u in g.index:
        for f in FINDINGS:
            if g.at[u, f] == 1:
                rows.append({"uid": u, "finding": f, "correct": int(r.at[u, f] == 1), "agree": float(s.at[u, f]),
                             "image": float(e.at[u, f"img_{f}"]), "retr": float(e.at[u, f"retr_{f}"])})
    c = pd.DataFrame(rows, columns=["uid", "finding", "correct", "agree", "image", "retr"])
    c["fused"] = c[["agree", "image", "retr"]].mean(axis=1)
    return c


def max_false_score(claims: pd.DataFrame, source: str) -> np.ndarray:
    """Per report that asserts >= 1 finding: highest score among its false claims (-inf if all are correct)."""
    worst = claims.assign(s=np.where(claims["correct"] == 0, claims[source], -np.inf)).groupby("uid")["s"].max()
    return worst.to_numpy(float)


def conformal_tau(r_cal: np.ndarray, alpha: float) -> float:
    """ceil((n+1)(1-alpha))-th smallest calibration score; +inf (keep nothing) when that rank exceeds n."""
    n = len(r_cal)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(np.inf) if k > n else float(np.sort(r_cal)[k - 1])


def evaluate(claims: pd.DataFrame, source: str, tau: float) -> Dict:
    kept = claims[claims[source] > tau]
    per_report = kept.groupby("uid")["correct"].min()
    n_reports = claims["uid"].nunique()
    n_correct = int(claims["correct"].sum())
    return {"tau": tau, "n_reports": int(n_reports), "n_claims": int(len(claims)),
            "violation_rate": float((per_report == 0).sum() / n_reports) if n_reports else float("nan"),
            "claims_kept": float(len(kept) / len(claims)) if len(claims) else float("nan"),
            "precision_kept": float(kept["correct"].mean()) if len(kept) else float("nan"),
            "correct_kept": float(kept["correct"].sum() / n_correct) if n_correct else float("nan")}


def edited_labels(gen: pd.DataFrame, claims: pd.DataFrame, source: str, tau: float, labels: List[str]) -> pd.DataFrame:
    """Greedy label matrix with removed claims set to negative; a report left with no finding becomes normal."""
    out = gen.set_index("uid")[labels].copy()
    removed = claims[claims[source] <= tau]
    for u, f in zip(removed["uid"], removed["finding"]):
        out.at[u, f] = 0
    emptied = out.index.isin(removed["uid"]) & (out[FINDINGS].sum(axis=1) == 0)
    out.loc[emptied, "No Finding"] = 1
    return out.reset_index()


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
