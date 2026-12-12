"""
Conformal Alignment (FDR) next to the DR-042 Hoeffding certificate, on IU and CheXpert Plus (DR-051).

Aligned report: example F1 >= 0.5. Scores and calibration exactly as DR-042 (MAIRA-2: 5-fold out-of-fold val ridge
scores). External: IU calibration applied to pooled A+B, and cohort-A calibration applied to B (exploratory).
Outputs (aggregates): results/s3/alignment_certificate.json, results_chexpert/summary/alignment_certificate.json
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import copy
import json

import numpy as np
import pandas as pd

from src.evaluation.review_guarantee import DELTA, scores
from src.uncertainty.conformal_alignment import select
from src.uncertainty.review_features import FEATURES, ridge_scorer
from src.uncertainty.selective_guarantee import certify, out_of_fold

ALPHAS = (0.2, 0.3, 0.4)
F1_ALIGNED = 0.5
MODELS = {"LLaVA-Med": ("results", "s1", "llava"), "MAIRA-2": ("results_maira2", "s0", "maira2")}


def compare(u_cal, f1_cal, u_test, f1_test) -> dict:
    a_cal, a_test = f1_cal >= F1_ALIGNED, f1_test >= F1_ALIGNED
    certs = certify(u_cal, (~a_cal).astype(float), delta=DELTA)
    out = {"n_cal": int(len(u_cal)), "n_test": int(len(u_test)), "test_misaligned_rate": float((~a_test).mean()),
           "alphas": {}}
    for a in ALPHAS:
        keep_ca = select(u_cal, a_cal, u_test, a)
        ok = [c for c in certs if c["certified_risk"] <= a]
        thr = max(ok, key=lambda c: c["target_coverage"])["threshold"] if ok else -np.inf
        keep_h = u_test <= thr
        out["alphas"][str(a)] = {
            name: {"selected": float(k.mean()), "n_selected": int(k.sum()),
                   "false_discovery_proportion": float((~a_test[k]).mean()) if k.any() else 0.0}
            for name, k in (("conformal_alignment", keep_ca), ("hoeffding", keep_h))}
    return out


def show(title, r):
    print(f"\n== {title}: n_cal {r['n_cal']}, n_test {r['n_test']}, misaligned {r['test_misaligned_rate']:.3f}")
    for a, by in r["alphas"].items():
        print(f"  alpha {a}: " + " | ".join(f"{k} sel {v['selected']:.3f} FDP {v['false_discovery_proportion']:.3f}"
                                            for k, v in by.items()))


def main():
    from src.pipeline.common import load_configs, load_reference_labels, path
    from src.pipeline.tune_review_flag import feature_table

    dcfg, ecfg = load_configs()
    seed = dcfg["project"]["seed"]
    ref = load_reference_labels(ecfg)
    ext_ref = pd.concat([ref] + [pd.read_csv(path(f"results_chexpert/llava_labels/labels_{c}.csv")) for c in "AB"])
    iu, ext = {"spec": "DR-051", "aligned": f"example F1 >= {F1_ALIGNED}", "models": {}}, {"spec": "DR-051", "models": {}}
    for name, (rdir, stage, prefix) in MODELS.items():
        cfg = copy.deepcopy(ecfg)
        cfg["paths"]["results_dir"] = rdir
        spec = json.loads((path(rdir) / "s3" / "review_flagger_v2.json").read_text())
        _, Xv, rv, _, _ = feature_table(cfg, "val", ref, stage)
        _, Xt, rt, _, _ = feature_table(cfg, "test", ref, stage)
        uv = (out_of_fold(Xv, rv, ridge_scorer(FEATURES, float(spec["l2"])), seed=seed)
              if spec["type"] == "ridge" else scores(spec, Xv))
        iu["models"][name] = compare(uv, 1 - rv, scores(spec, Xt), 1 - rt)
        show(f"IU test, {name}", iu["models"][name])
        ext_u, ext_f1 = {}, {}
        for c in "AB":
            cfg["paths"]["results_dir"] = f"results_chexpert/{prefix}_{c}"
            _, Xc, rc, _, _ = feature_table(cfg, "test", ext_ref, stage)
            ext_u[c], ext_f1[c] = scores(spec, Xc), 1 - rc
        pooled_u, pooled_f1 = np.concatenate([ext_u["A"], ext_u["B"]]), np.concatenate([ext_f1["A"], ext_f1["B"]])
        ext["models"][name] = {"iu_calibrated_pooled": compare(uv, 1 - rv, pooled_u, pooled_f1),
                               "local_A_calibrated_B": compare(ext_u["A"], ext_f1["A"], ext_u["B"], ext_f1["B"])}
        for k, r in ext["models"][name].items():
            show(f"CheXpert Plus {k}, {name}", r)
    (path("results/s3") / "alignment_certificate.json").write_text(json.dumps(iu, indent=2))
    (path("results_chexpert/summary") / "alignment_certificate.json").write_text(json.dumps(ext, indent=2))


if __name__ == "__main__":
    main()
