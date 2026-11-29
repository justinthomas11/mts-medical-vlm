"""
Conformal-style risk certificates for the committed review flags (DR-042), for LLaVA-Med S3' and MAIRA-2.

Calibration = val (MAIRA-2: 5-fold out-of-fold ridge scores, since its flag was fitted on val); thresholds are
then applied to test once. Primary operating point: coverage 0.8 (20% review budget).

Output: results/s3/review_guarantee.json
Usage:  python src/evaluation/review_guarantee.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import copy
import json

import numpy as np

from src.uncertainty.review_features import FEATURES, LinearRiskModel, ridge_scorer
from src.uncertainty.selective_guarantee import apply, certify, out_of_fold

DELTA = 0.1


def scores(spec, X):
    if spec["type"] == "ridge":
        return LinearRiskModel.from_dict(spec).score(X)
    col = FEATURES.index(spec["type"].split(":")[1])
    return spec["sign"] * X[:, col]


def main():
    from src.pipeline.common import load_configs, load_reference_labels, path
    from src.pipeline.tune_review_flag import feature_table

    dcfg, ecfg = load_configs()
    seed = dcfg["project"]["seed"]
    ref = load_reference_labels(ecfg)
    out = {"delta": DELTA, "loss": "1 - example F1", "primary_coverage": 0.8, "models": {}}
    for name, rdir, stage in (("LLaVA-Med S3'", ecfg["paths"]["results_dir"], "s1"), ("MAIRA-2 S3'", "results_maira2", "s0")):
        cfg = copy.deepcopy(ecfg)
        cfg["paths"]["results_dir"] = rdir
        spec = json.loads((path(rdir) / "s3" / "review_flagger_v2.json").read_text())
        _, Xv, rv, _, _ = feature_table(cfg, "val", ref, stage)
        _, Xt, rt, _, _ = feature_table(cfg, "test", ref, stage)
        if spec["type"] == "ridge":
            uv = out_of_fold(Xv, rv, ridge_scorer(FEATURES, float(spec["l2"])), seed=seed)
            cal = "5-fold out-of-fold val scores"
        else:
            uv = scores(spec, Xv)
            cal = "val scores (no fitted weights)"
        rows = apply(certify(uv, rv, delta=DELTA), scores(spec, Xt), rt)
        out["models"][name] = {"flag": spec["type"], "calibration": cal, "n_val": int(len(rv)), "n_test": int(len(rt)),
                               "test_full_coverage_risk": float(rt.mean()), "operating_points": rows}
        print(f"\n{name} ({spec['type']}; {cal}); test risk keeping all = {rt.mean():.3f}")
        print("  cov  val_cov  certified  test_cov  test_risk  ok")
        for r in rows:
            print(f"  {r['target_coverage']:.1f}  {r['cal_coverage']:.3f}    {r['certified_risk']:.3f}      "
                  f"{r['test_coverage']:.3f}     {r['test_selective_risk']:.3f}   {r['within_certificate']}")
    p = path(ecfg["paths"]["results_dir"]) / "s3" / "review_guarantee.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved {p}")


if __name__ == "__main__":
    main()
