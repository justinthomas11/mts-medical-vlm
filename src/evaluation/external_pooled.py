"""
Pooled CheXpert Plus analysis (DR-048, amendment 2): cohorts A + B concatenated (primary) and each cohort alone
(secondary), for every system in one results folder per cohort. Levels per system and paired study bootstrap
(B = 2,000, seed 42) of a target system minus each other one. Reads the git-ignored per-study files and writes
aggregates only, to results_chexpert/summary/ (the only CheXpert outputs that may be committed).

Usage: python src/evaluation/external_pooled.py [--target MAIRA-2 | --target S0]
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
from typing import Dict

import numpy as np
import pandas as pd

from src.evaluation.bootstrap_ci import _labels_frame, compare_text_stages, micro_f1, paired_bootstrap
from src.evaluation.clinical_metrics import hallucination_rate
from src.evaluation.compare_baselines import macro_f1

SYSTEMS = {"MAIRA-2": ("maira2", "s0", ""), "S0": ("llava", "s0", ""), "S1": ("llava", "s1", ""),
           "copy_top1": ("llava", "baselines", "_retrieval_top1"), "constant": ("llava", "baselines", "_template")}


def levels(y: np.ndarray, pred: np.ndarray, rg: np.ndarray) -> Dict:
    h = hallucination_rate(y, pred)
    return {"micro_f1": micro_f1(y, pred), "macro_f1": macro_f1(y, pred),
            "hallucination": None if np.isnan(h) else h, "radgraph_f1": float(rg.mean())}


def analyse(y: np.ndarray, pred: Dict[str, np.ndarray], rg: Dict[str, np.ndarray], target: str,
            n_boot: int = 2000, seed: int = 42) -> Dict:
    out = {"n": int(len(y)), "levels": {s: levels(y, pred[s], rg[s]) for s in pred}, "deltas": {}}
    for s in pred:
        if s == target:
            continue
        cmp = compare_text_stages(y, pred[target], pred[s], rg[target], rg[s], n_boot, seed)
        cmp["chexbert_macro_f1"] = paired_bootstrap(
            lambda i: macro_f1(y[i], pred[target][i]) - macro_f1(y[i], pred[s][i]), len(y), n_boot, seed)
        out["deltas"][f"{target}_minus_{s}"] = cmp
    return out


def load(root: Path, cohorts: str, systems: Dict):
    ref, pred, rg = [], {s: [] for s in systems}, {s: [] for s in systems}
    for c in cohorts:
        lab = pd.read_csv(root / "llava_labels" / f"labels_{c}.csv")
        uids = sorted(lab["uid"])
        ref.append(_labels_frame(lab, uids))
        for s, (prefix, sub, suf) in systems.items():
            folder = root / f"{prefix}_{c}" / sub
            pred[s].append(_labels_frame(pd.read_csv(folder / f"chexbert_generated_test{suf}.csv"), uids))
            rep = pd.read_csv(folder / f"per_report_test{suf}.csv").set_index("uid")
            if sorted(rep.index) != uids:
                raise SystemExit(f"{prefix}_{c}/{sub}{suf}: scored studies differ from the cohort labels")
            rg[s].append(rep.loc[uids, "radgraph_f1"].to_numpy())
    return np.vstack(ref), {s: np.vstack(v) for s, v in pred.items()}, {s: np.concatenate(v) for s, v in rg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_chexpert")
    ap.add_argument("--target", default="MAIRA-2", help="MAIRA-2 (DR-048 primary) or S0 (LLaVA-Med arm only)")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    root = PROJECT_ROOT / args.root
    systems = SYSTEMS if args.target == "MAIRA-2" else {k: v for k, v in SYSTEMS.items() if k != "MAIRA-2"}

    out = {"dataset": "CheXpert Plus (DR-048)", "primary": "pooled A+B", "n_boot": args.n_boot, "seed": 42,
           "convention": f"delta = {args.target} minus system"}
    for name, cohorts in (("pooled", "AB"), ("A", "A"), ("B", "B")):
        out[name] = analyse(*load(root, cohorts, systems), args.target, args.n_boot)
    dst = root / "summary"
    dst.mkdir(exist_ok=True)
    path = dst / ("maira2_pooled_metrics.json" if args.target == "MAIRA-2" else "llava_pooled_metrics.json")
    path.write_text(json.dumps(out, indent=2))
    for s, l in out["pooled"]["levels"].items():
        print(s, {k: None if v is None else round(v, 3) for k, v in l.items()})
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
