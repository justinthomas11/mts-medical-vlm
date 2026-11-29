"""
Selective risk guarantee for the review flag (DR-042), in the style of Geifman and El-Yaniv (2017).

Loss per report = 1 - example F1. For each candidate coverage c in a fixed grid of K values, the threshold
is the c-quantile of the calibration (val) scores; reports with u <= threshold are kept. The certified
selective risk is the kept mean loss + sqrt(ln(K / delta) / (2 m)) (Hoeffding, union bound over the K
thresholds), m = kept calibration reports. With probability >= 1 - delta over the calibration draw, every
threshold's true selective risk lies below its certificate.
"""

from typing import Dict, List, Sequence

import numpy as np

COVERAGES = tuple(round(0.1 * i, 1) for i in range(1, 11))


def hoeffding_ucb(losses: np.ndarray, delta: float) -> float:
    m = len(losses)
    return float(losses.mean() + np.sqrt(np.log(1.0 / delta) / (2 * m))) if m else float("inf")


def certify(u_cal: np.ndarray, loss_cal: np.ndarray, coverages: Sequence[float] = COVERAGES,
            delta: float = 0.1) -> List[Dict]:
    """One certificate per target coverage, computed on the calibration split only."""
    k = len(coverages)
    out = []
    for c in coverages:
        thr = float(np.quantile(u_cal, c)) if c < 1.0 else float(np.inf)
        keep = u_cal <= thr
        out.append({"target_coverage": float(c), "threshold": thr, "cal_coverage": float(keep.mean()),
                    "cal_selective_risk": float(loss_cal[keep].mean()),
                    "certified_risk": hoeffding_ucb(loss_cal[keep], delta / k)})
    return out


def apply(certs: List[Dict], u: np.ndarray, loss: np.ndarray) -> List[Dict]:
    """Applies each calibrated threshold to a held-out split, unchanged."""
    rows = []
    for c in certs:
        keep = u <= c["threshold"]
        risk = float(loss[keep].mean()) if keep.any() else float("nan")
        rows.append({**c, "test_coverage": float(keep.mean()), "test_selective_risk": risk,
                     "within_certificate": bool(risk <= c["certified_risk"])})
    return rows


def out_of_fold(X: np.ndarray, risk: np.ndarray, make_scorer, n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Out-of-fold scores with the same fold scheme as review_features.cv_aurc."""
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(risk)), n_folds)
    u = np.empty(len(risk))
    for k in range(n_folds):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        u[te] = make_scorer(X[tr], risk[tr])(X[te])
    return u
