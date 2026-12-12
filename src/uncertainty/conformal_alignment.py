"""Conformal Alignment (Gui, Jin and Ren, NeurIPS 2024): select reports with false discovery rate control (DR-051).

Scores u: lower = more trusted. A calibration report is misaligned when aligned == False.
"""

import numpy as np


def conformal_pvalues(u_cal: np.ndarray, aligned_cal: np.ndarray, u_test: np.ndarray) -> np.ndarray:
    """p_j = (1 + #{misaligned calibration reports with u_i <= u_j}) / (n_cal + 1)."""
    bad = np.sort(u_cal[~aligned_cal.astype(bool)])
    return (1 + np.searchsorted(bad, u_test, side="right")) / (len(u_cal) + 1)


def benjamini_hochberg(p: np.ndarray, alpha: float) -> np.ndarray:
    """Boolean mask of the BH selection at level alpha."""
    m = len(p)
    order = np.argsort(p, kind="stable")
    passed = p[order] <= alpha * np.arange(1, m + 1) / m
    keep = np.zeros(m, dtype=bool)
    if passed.any():
        keep[order[: np.max(np.nonzero(passed)) + 1]] = True
    return keep


def select(u_cal, aligned_cal, u_test, alpha: float) -> np.ndarray:
    return benjamini_hochberg(conformal_pvalues(u_cal, aligned_cal, u_test), alpha)
