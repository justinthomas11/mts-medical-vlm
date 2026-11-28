"""
Retrieval comparison on one split (DR-040): copy-top-1 with RAD-DINO retrieval vs copy-top-1 with the
original CLIP retrieval vs LLaVA-Med S0/S1, paired bootstrap (B = 2,000, seed 42).

delta = copy-top-1 (RAD-DINO) minus comparator, for CheXbert micro/macro-F1, hallucination rate, RadGraph F1.
Output: results/rag_raddino/comparison_<split>.json
Usage:  python src/evaluation/compare_retrievers.py --split test
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json

from src.evaluation.bootstrap_ci import _labels
from src.evaluation.compare_models import compare_systems, load_system

TARGET = "copy_top1_raddino"


def main():
    from src.pipeline.common import labels_for, load_configs, load_reference_labels, path

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    dcfg, ecfg = load_configs()
    res = path(ecfg["paths"]["results_dir"])
    sp = args.split
    systems = {TARGET: load_system(res / "baselines", f"{sp}_retrieval_top1_rag_raddino"),
               "copy_top1_clip": load_system(res / "baselines", f"{sp}_retrieval_top1"),
               "LLaVA-Med S0": load_system(res / "s0", sp), "LLaVA-Med S1": load_system(res / "s1", sp)}
    uids = sorted(set.intersection(*(set(rep.index) for rep, _ in systems.values())))
    if any(len(rep) != len(uids) for rep, _ in systems.values()):
        raise SystemExit("Systems were scored on different patients; paired comparison impossible.")
    y = labels_for(load_reference_labels(ecfg), uids)
    pred = {s: _labels(p, uids) for s, (_, p) in systems.items()}
    rg = {s: rep.loc[uids, "radgraph_f1"].to_numpy() for s, (rep, _) in systems.items() if "radgraph_f1" in rep}
    out = {"split": sp, "n_patients": len(uids), "n_boot": args.n_boot, "seed": dcfg["project"]["seed"],
           "convention": f"delta = {TARGET} minus comparator",
           "comparisons": compare_systems(y, pred, rg, TARGET, args.n_boot, dcfg["project"]["seed"])}
    for key, cmp in out["comparisons"].items():
        for metric, r in cmp.items():
            txt = ("undefined" if r["delta"] is None else
                   f"delta={r['delta']:+.4f} CI95=[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] p={r['p_value']:.3f}")
            print(f"{key:35s} {metric:20s} {txt}")
    p = res / "rag_raddino" / f"comparison_{sp}.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved {p}")


if __name__ == "__main__":
    main()
