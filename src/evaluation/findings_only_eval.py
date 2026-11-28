"""
Secondary, findings-only text evaluation (DR-037).

The primary references join FINDINGS and IMPRESSION. MAIRA-2 (DR-035) writes only findings, so lexical
metrics and RadGraph F1 are also computed against the reference FINDINGS section alone, on the patients
whose report has one. Every system is treated the same way: the hypothesis is the part of the generated
report before any "IMPRESSION:" marker, with a leading "FINDINGS:" removed. CheXbert labels (primary
clinical metric) are unchanged and still come from the full reference.

Output: results/findings_only/findings_only_<split>.json and per_report_<split>.csv (one row per
patient and system, so metrics can be recomputed).
Usage:  python src/evaluation/findings_only_eval.py --split test \
            --system "LLaVA-Med S0=results/s0/generations_test.jsonl" --system "MAIRA-2=results_maira2/s0/generations_test.jsonl"
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import re
from typing import Dict, List

import pandas as pd

from src.evaluation.evaluate_stage import load_generations

_IMPRESSION = re.compile(r"\bIMPRESSION\s*:", re.IGNORECASE)
_FINDINGS = re.compile(r"^\s*FINDINGS\s*:\s*", re.IGNORECASE)


def findings_section(text: str) -> str:
    """Text before the first 'IMPRESSION:' marker, without a leading 'FINDINGS:' header."""
    text = text or ""
    m = _IMPRESSION.search(text)
    if m:
        text = text[:m.start()]
    return _FINDINGS.sub("", text).strip()


def findings_references(processed: pd.DataFrame, uids: List[int]) -> Dict[int, str]:
    """uid -> cleaned reference findings, only for patients whose findings section is non-empty."""
    f = processed.set_index("uid")["clean_findings"].fillna("").astype(str).str.strip()
    return {u: f.loc[u] for u in uids if f.loc[u]}


def main():
    from src.evaluation.nlg_metrics import lexical_metrics, radgraph_f1
    from src.pipeline.common import load_benchmark, load_configs, path

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--system", action="append", required=True, help='"NAME=path/to/generations_<split>.jsonl"')
    ap.add_argument("--skip-radgraph", action="store_true")
    args = ap.parse_args()

    dcfg, ecfg = load_configs()
    systems = {}
    for spec in args.system:
        name, p = spec.split("=", 1)
        systems[name] = {r["uid"]: r["generated_report"] for r in load_generations(path(p))}
    common = sorted(set.intersection(*(set(s) for s in systems.values())))
    refs = findings_references(load_benchmark(dcfg), common)
    uids = [u for u in common if u in refs]
    ref_list = [refs[u] for u in uids]

    out = {"split": args.split, "n_patients_common": len(common), "n_with_findings": len(uids),
           "reference": "clean_findings section only", "systems": {}}
    per_rows = []
    for name, gens in systems.items():
        hyps = [findings_section(gens[u]) for u in uids]
        m = {"lexical": lexical_metrics(ref_list, hyps),
             "empty_hypothesis_rate": float(sum(not h for h in hyps) / len(hyps))}
        rg = None
        if not args.skip_radgraph:
            rg = radgraph_f1(ref_list, hyps, reward_level=ecfg["evaluation"]["radgraph_reward_level"])
            m["radgraph_f1"] = rg["radgraph_f1"]
        out["systems"][name] = m
        for i, u in enumerate(uids):
            per_rows.append({"system": name, "uid": u, "radgraph_f1": rg["per_report"][i] if rg else None})
        print(f"{name:20s} BLEU-4 {m['lexical']['bleu_4']:.4f} ROUGE-L {m['lexical']['rouge_l']:.4f}"
              + (f" RadGraph {m['radgraph_f1']:.4f}" if rg else ""))

    out_dir = path(ecfg["paths"]["results_dir"]) / "findings_only"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"findings_only_{args.split}.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(per_rows).to_csv(out_dir / f"per_report_{args.split}.csv", index=False)
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()
