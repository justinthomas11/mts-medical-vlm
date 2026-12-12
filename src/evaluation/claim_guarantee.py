"""
Claim-level conformal factuality on IU and its transfer to CheXpert Plus (DR-050).

Needs results/claims/evidence_{val,test}.csv (src/pipeline/claim_evidence.py) and, for the external part,
results_chexpert/evidence/evidence_test.csv from the Kaggle evidence notebook (cohorts A and B, git-ignored).

Outputs (aggregates only): results/claims/claim_guarantee_iu.json, results_chexpert/summary/claim_guarantee.json
Usage: python src/evaluation/claim_guarantee.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json

import numpy as np
import pandas as pd

from src.evaluation.chexbert_scorer import CHEXBERT_LABELS
from src.evaluation.clinical_metrics import clinical_efficacy, hallucination_rate
from src.uncertainty.claim_verification import (ALPHAS, SOURCES, auroc, build_claims, conformal_tau, edited_labels,
                                                evaluate, max_false_score)
from src.xai.localization import wilson_interval

ROOT = PROJECT_ROOT
IU_REF = ROOT / "results/labels/chexbert_reference.csv"
SYSTEMS = {"LLaVA-Med S1": ("results/s1", "llava", "s1"), "MAIRA-2": ("results_maira2/s0", "maira2", "s0")}


def load_iu(sysdir: str, split: str):
    d = ROOT / sysdir
    gen = pd.read_csv(d / f"chexbert_generated_{split}_s3.csv")
    smp = pd.read_csv(d / f"chexbert_samples_{split}_s3.csv")
    ev = pd.read_csv(ROOT / "results/claims" / f"evidence_{split}.csv")
    ref = pd.read_csv(IU_REF)
    return gen, smp, ref[ref["uid"].isin(gen["uid"])], ev


def load_ext(prefix: str, stage: str, cohort: str, ev: pd.DataFrame):
    d = ROOT / "results_chexpert" / f"{prefix}_{cohort}" / stage
    gen = pd.read_csv(d / "chexbert_generated_test_s3.csv")
    smp = pd.read_csv(d / "chexbert_samples_test_s3.csv")
    ref = pd.read_csv(ROOT / "results_chexpert/llava_labels" / f"labels_{cohort}.csv")
    return gen, smp, ref, ev[ev["uid"].isin(gen["uid"])]


def label_metrics(gen: pd.DataFrame, ref: pd.DataFrame) -> dict:
    r = ref.set_index("uid").loc[gen["uid"], CHEXBERT_LABELS].to_numpy(np.int8)
    p = gen[CHEXBERT_LABELS].to_numpy(np.int8)
    ce = clinical_efficacy(r, p)
    return {"micro_f1": ce["micro_14"]["f1"], "macro_f1": ce["macro_14"]["f1"],
            "hallucination_rate": hallucination_rate(r, p)}


def guarantee_block(cal_claims, test_claims, gen_test, ref_test) -> dict:
    out = {"auroc": {s: auroc(test_claims["correct"].to_numpy(), test_claims[s].to_numpy()) for s in SOURCES},
           "test_claim_precision": float(test_claims["correct"].mean()),
           "test_reports_with_claims": int(test_claims["uid"].nunique()),
           "test_reports_with_false_claim": int((test_claims.groupby("uid")["correct"].min() == 0).sum()),
           "unedited": label_metrics(gen_test, ref_test), "alphas": {}}
    for a in ALPHAS:
        out["alphas"][str(a)] = {}
        for s in SOURCES:
            tau = conformal_tau(max_false_score(cal_claims, s), a)
            m = evaluate(test_claims, s, tau)
            v = round(m["violation_rate"] * m["n_reports"])
            m["violation_ci95"] = wilson_interval(int(v), m["n_reports"])
            m["holds"] = bool(m["violation_rate"] <= a)
            m["edited"] = label_metrics(edited_labels(gen_test, test_claims, s, tau, CHEXBERT_LABELS), ref_test)
            out["alphas"][str(a)][s] = m
    return out


def show(title: str, block: dict) -> None:
    print(f"\n== {title}: {block['test_reports_with_claims']} reports with claims "
          f"({block['test_reports_with_false_claim']} with a false claim), claim precision "
          f"{block['test_claim_precision']:.3f}; AUROC " + ", ".join(f"{s} {v:.3f}" for s, v in block["auroc"].items()))
    for a, by in block["alphas"].items():
        for s, m in by.items():
            print(f"  alpha {a} {s:6s} viol {m['violation_rate']:.3f} [{m['violation_ci95'][0]:.3f},"
                  f"{m['violation_ci95'][1]:.3f}] {'ok ' if m['holds'] else 'FAIL'} kept {m['claims_kept']:.2f} "
                  f"prec {m['precision_kept']:.3f} correct_kept {m['correct_kept']:.2f} | edited micro "
                  f"{m['edited']['micro_f1']:.3f} halluc {m['edited']['hallucination_rate']:.3f}")


def main():
    iu, ext = {"spec": "DR-050", "systems": {}}, {"spec": "DR-050", "systems": {}}
    ev_ext_p = ROOT / "results_chexpert/evidence/evidence_test.csv"
    ev_ext = pd.read_csv(ev_ext_p) if ev_ext_p.exists() else None
    for name, (sysdir, prefix, stage) in SYSTEMS.items():
        cal = build_claims(*load_iu(sysdir, "val"))
        gen_t, smp_t, ref_t, ev_t = load_iu(sysdir, "test")
        block = guarantee_block(cal, build_claims(gen_t, smp_t, ref_t, ev_t), gen_t, ref_t)
        block["n_cal_reports_with_claims"] = int(cal["uid"].nunique())
        iu["systems"][name] = block
        show(f"IU test, {name} (calibrated on IU val)", block)
        if ev_ext is None:
            continue
        parts = {c: load_ext(prefix, stage, c, ev_ext) for c in ("A", "B")}
        claims = {c: build_claims(*parts[c]) for c in parts}
        pooled = [pd.concat([parts[c][i] for c in parts]) for i in range(4)]
        e = {"iu_calibrated_pooled": guarantee_block(cal, pd.concat(claims.values()), pooled[0], pooled[2]),
             "iu_calibrated_B": guarantee_block(cal, claims["B"], parts["B"][0], parts["B"][2]),
             "local_A_calibrated_B": guarantee_block(claims["A"], claims["B"], parts["B"][0], parts["B"][2])}
        e["n_A_reports_with_claims"] = int(claims["A"]["uid"].nunique())
        ext["systems"][name] = e
        for k in ("iu_calibrated_pooled", "iu_calibrated_B", "local_A_calibrated_B"):
            show(f"CheXpert Plus {k}, {name}", e[k])
    (ROOT / "results/claims/claim_guarantee_iu.json").write_text(json.dumps(iu, indent=2))
    if ev_ext is not None:
        (ROOT / "results_chexpert/summary/claim_guarantee.json").write_text(json.dumps(ext, indent=2))


if __name__ == "__main__":
    main()
