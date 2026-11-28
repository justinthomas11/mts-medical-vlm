"""
Pre-registered base-model comparison (DR-038): LLaVA-Med S0/S1/S3 against a second base model's S0 and
S0 + uncertainty (e.g. MAIRA-2, DR-035), on the same test patients.

Every row uses stage_row() from build_ablation.py with NO localization, so explainability E = 0 for all rows
and the composite reduces to 0.4*D + 0.3*R (MTS without explanation credit). Grad-CAM explains LLaVA-Med's
encoder through a separate head, so it is credited to neither model here; the S2 effect is reported
separately in the main ablation. The review-flag AURC comes from each model's review_flag_v2_<split>.json.

Outputs: <model-dir>/model_comparison_<split>.csv and .md
Usage:   python src/evaluation/build_model_comparison.py --model-dir results_maira2 --name MAIRA-2 --split test
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.evaluation.build_ablation import stage_row, to_markdown


def _load(p: Path) -> Optional[Dict]:
    return json.loads(p.read_text()) if p.exists() else None


def comparison_rows(entries: List[Tuple[str, Dict, Optional[Dict]]], weights: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """entries: (row name, metrics dict, review-flag-v2 dict or None). Localization is never credited."""
    rows = []
    for name, m, flag in entries:
        row = stage_row(name, m, None, weights)
        row["aurc_flag_v2"] = flag.get("aurc") if flag else None
        row["flag_v2_rate"] = flag.get("flag_rate") if flag else None
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    from src.pipeline.common import load_configs, path

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--name", default="MAIRA-2")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    args = ap.parse_args()

    _, ecfg = load_configs()
    base = path(ecfg["paths"]["results_dir"])
    other = path(args.model_dir)
    sp = args.split
    entries = [
        ("LLaVA-Med S0", _load(base / "s0" / f"metrics_{sp}.json"), None),
        ("LLaVA-Med S1 (+RAG)", _load(base / "s1" / f"metrics_{sp}.json"), None),
        ("LLaVA-Med S3 (+RAG, +Unc.)", _load(base / "s1" / f"metrics_{sp}_s3.json"),
         _load(base / "s3" / f"review_flag_v2_{sp}.json")),
        (f"{args.name} S0", _load(other / "s0" / f"metrics_{sp}.json"), None),
        (f"{args.name} S0 (+Unc.)", _load(other / "s0" / f"metrics_{sp}_s3.json"),
         _load(other / "s3" / f"review_flag_v2_{sp}.json")),
    ]
    missing = [n for n, m, _ in entries if m is None]
    if missing:
        raise SystemExit(f"missing metric files for: {missing}")
    df = comparison_rows(entries, {"primary": ecfg["mts"]["weights"], **ecfg["mts"]["sensitivity_weights"]})
    df.to_csv(other / f"model_comparison_{sp}.csv", index=False)
    cols = ["stage", "n_reports", "bleu_4", "rouge_l", "chexbert_micro_f1", "chexbert_macro_f1", "radgraph_f1",
            "hallucination_rate", "ece", "aurc_flag_v2", "flag_v2_rate", "diagnostic", "reliability", "mts_primary"]
    md = (f"# Base-model comparison ({sp}, DR-038)\n\nExplainability is credited to no row (E = 0), so "
          f"mts_primary = 0.4*D + 0.3*R.\n\n" + to_markdown(df[cols]) + "\n")
    (other / f"model_comparison_{sp}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
