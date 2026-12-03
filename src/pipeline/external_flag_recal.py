"""
Local re-selection of the review flag on CheXpert Plus (DR-049, exploratory). The unchanged DR-028 selection
(candidates, 5-fold CV AURC, 20% budget) is run on cohort A (CheXpert Plus validation split) and the selected
flag is applied once to cohort B. Reads the git-ignored per-study outputs; writes aggregates only to
results_chexpert/summary/llava_flag_local.json.

Usage: python src/pipeline/external_flag_recal.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import os

import numpy as np

from src.pipeline.common import load_configs, load_reference_labels
from src.pipeline.tune_review_flag import feature_table, flag_report, signed_single, v1_scorer
from src.uncertainty.review_features import FEATURES, LinearRiskModel, cv_aurc, ridge_scorer

ROOT = PROJECT_ROOT / "results_chexpert"


def cohort(c: str):
    os.environ["MTS_RESULTS_DIR"] = str(ROOT / f"llava_{c}")
    os.environ["MTS_EXTERNAL_LABELS"] = str(ROOT / "llava_labels" / f"labels_{c}.csv")
    _, ecfg = load_configs()
    _, X, risk, y_true, y_pred = feature_table(ecfg, "test", load_reference_labels(ecfg), "s1")
    return X, risk, y_true, y_pred


def main():
    dcfg, ecfg = load_configs()
    seed, budget = dcfg["project"]["seed"], ecfg["uncertainty"].get("review_budget", 0.2)
    Xa, ra, _, _ = cohort("A")
    Xb, rb, yb, pb = cohort("B")

    candidates = {"v1_entropy+disagreement_percentiles": v1_scorer}
    for i, name in enumerate(FEATURES):
        candidates[f"single:{name}"] = signed_single(i)
    for l2 in (1.0, 10.0, 100.0):
        candidates[f"ridge_all_l2={l2:g}"] = ridge_scorer(FEATURES, l2)
    cv = {name: cv_aurc(Xa, ra, make, seed=seed) for name, make in candidates.items()}
    best = min(cv, key=cv.get)
    score = (LinearRiskModel(FEATURES, float(best.split("=")[1])).fit(Xa, ra).score if best.startswith("ridge")
             else candidates[best](Xa, ra))
    threshold = float(np.quantile(score(Xa), 1.0 - budget))
    rep_b = flag_report(score(Xb), threshold, rb, yb, pb)
    iu_spec = json.loads((ROOT / "llava_B" / "s3" / "review_flag_v2_test.json").read_text())

    out = {"decision": "DR-049 (exploratory, post hoc)", "selected_on": "cohort A (62 studies)", "applied_to": "cohort B",
           "cv_aurc_A": cv, "selected": best, "A_full_coverage_risk": float(ra.mean()), "threshold": threshold,
           "B_local_flag": rep_b, "B_iu_spec_aurc": iu_spec["aurc"]}
    dst = ROOT / "summary" / "llava_flag_local.json"
    dst.write_text(json.dumps(out, indent=2))
    print("selected on A:", best, "| CV AURC", round(cv[best], 4), "| A risk", round(float(ra.mean()), 4))
    print("B, local flag:", {k: round(v, 4) if isinstance(v, float) else v for k, v in rep_b.items()})
    print("B, IU-spec flag AURC:", round(iu_spec["aurc"], 4))
    print(f"Saved {dst}")


if __name__ == "__main__":
    main()
