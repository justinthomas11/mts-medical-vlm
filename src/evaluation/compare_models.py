"""
Paired bootstrap of a second base model's S0 (DR-035, e.g. MAIRA-2 in results_maira2/s0) against
LLaVA-Med S0/S1 and the non-VLM baselines (DR-033), on the same patients.

delta = second model minus comparator, for CheXbert micro-F1, macro-F1 (14), hallucination rate and
RadGraph F1 (B = 2,000 patient resamples, seed 42). Undefined metrics are reported as missing.

Output: <model-dir>/comparison_<split>.json
Usage:  python src/evaluation/compare_models.py --model-dir results_maira2 --name MAIRA-2 --split test
        python src/evaluation/compare_models.py --model-dir results_s1raddino --stage s1 --name "LLaVA-Med S1 (RAD-DINO RAG)"
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.evaluation.bootstrap_ci import _labels, compare_text_stages, paired_bootstrap
from src.evaluation.compare_baselines import macro_f1

COMPARATORS = {"LLaVA-Med S0": ("s0", "{split}"), "LLaVA-Med S1": ("s1", "{split}"),
               "template": ("baselines", "{split}_template"), "retrieval_top1": ("baselines", "{split}_retrieval_top1")}


def load_system(folder: Path, name: str) -> Tuple[pd.DataFrame, Path]:
    rep = pd.read_csv(folder / f"per_report_{name}.csv").set_index("uid")
    return rep, folder / f"chexbert_generated_{name}.csv"


def compare_systems(y_true: np.ndarray, pred: Dict[str, np.ndarray], rg: Dict[str, np.ndarray], target: str,
                    n_boot: int = 2000, seed: int = 42) -> Dict:
    """Paired deltas target minus every other system in `pred` (all arrays aligned on the same patients)."""
    out = {}
    n = len(y_true)
    for other in pred:
        if other == target:
            continue
        cmp = compare_text_stages(y_true, pred[target], pred[other], rg.get(target), rg.get(other), n_boot, seed)
        cmp["chexbert_macro_f1"] = paired_bootstrap(
            lambda i: macro_f1(y_true[i], pred[target][i]) - macro_f1(y_true[i], pred[other][i]), n, n_boot, seed)
        out[f"{target}_minus_{other}"] = cmp
    return out


def main():
    from src.pipeline.common import labels_for, load_configs, load_reference_labels, path

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="results folder of the second model, e.g. results_maira2")
    ap.add_argument("--name", default="MAIRA-2")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--stage", default="s0", help="subfolder of --model-dir (s1 for results_s1raddino, DR-043)")
    args = ap.parse_args()

    dcfg, ecfg = load_configs()
    seed = dcfg["project"]["seed"]
    base = path(ecfg["paths"]["results_dir"])
    model_dir = path(args.model_dir)

    systems = {args.name: load_system(model_dir / args.stage, args.split)}
    for name, (folder, pattern) in COMPARATORS.items():
        systems[name] = load_system(base / folder, pattern.format(split=args.split))
    uids = sorted(set.intersection(*(set(rep.index) for rep, _ in systems.values())))
    if any(len(rep) != len(uids) for rep, _ in systems.values()):
        raise SystemExit("Systems were scored on different patients; paired comparison impossible.")
    y_true = labels_for(load_reference_labels(ecfg), uids)
    pred = {s: _labels(p, uids) for s, (_, p) in systems.items()}
    rg = {s: rep.loc[uids, "radgraph_f1"].to_numpy() for s, (rep, _) in systems.items() if "radgraph_f1" in rep}

    out = {"split": args.split, "n_patients": len(uids), "n_boot": args.n_boot, "seed": seed,
           "convention": f"delta = {args.name} minus comparator",
           "comparisons": compare_systems(y_true, pred, rg, args.name, args.n_boot, seed)}
    for key, cmp in out["comparisons"].items():
        for metric, r in cmp.items():
            txt = ("undefined" if r["delta"] is None else
                   f"delta={r['delta']:+.4f} CI95=[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] p={r['p_value']:.3f}")
            print(f"{key:35s} {metric:20s} {txt}")

    out_path = model_dir / f"comparison_{args.split}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
