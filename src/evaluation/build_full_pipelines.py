"""
Full S0-S3 pipelines for both base models (DR-041, a revision reported apart from the DR-038 table).

Each model's S2'/S3' rows get explainability from a Grad-CAM head on that model's OWN image encoder:
LLaVA-Med -> CLIP head (hidden-layer CAM, DR-029); MAIRA-2 -> RAD-DINO-MAIRA-2 head (hidden-layer CAM, DR-039).
Every row with a heatmap also reports `explainability_center_prior`: the E that a content-free centred Gaussian
earns on the same IU pairs, and the MTS that row would get with it, so the head's contribution beyond the
prior is explicit.

Output: results/ablation/full_pipelines_<split>.{csv,md}
Usage:  python src/evaluation/build_full_pipelines.py --split test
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

Entry = Tuple[str, Dict, Optional[Dict], Optional[Dict]]   # name, metrics, localization summary, flag-v2 report


def _load(p: Path) -> Dict:
    if not p.exists():
        raise SystemExit(f"missing {p}")
    return json.loads(p.read_text())


def pipeline_rows(entries: List[Entry], weights: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    rows = []
    for name, m, loc, flag in entries:
        row = stage_row(name, m, loc, weights)
        if flag is not None:
            row["aurc"], row["review_flag_rate"] = flag["aurc"], flag["flag_rate"]
        if loc is not None:
            prior = stage_row(name, m, {"all_positive_pairs": loc["center_prior_pairs"]}, weights)
            row["explainability_center_prior"] = prior["explainability"]
            row["mts_primary_center_prior"] = prior["mts_primary"]
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    from src.pipeline.common import load_configs, path

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="test")
    args = ap.parse_args()
    _, ecfg = load_configs()
    res = path(ecfg["paths"]["results_dir"])
    mai = path("results_maira2")
    sp = args.split
    clip_loc = _load(res / "s2" / f"localization_{sp}_camhidden_summary.json")
    rad_loc = _load(res / "s2" / f"localization_{sp}_camhidden_raddino_summary.json")
    entries: List[Entry] = [
        ("LLaVA-Med S0", _load(res / "s0" / f"metrics_{sp}.json"), None, None),
        ("LLaVA-Med S1 (+RAG)", _load(res / "s1" / f"metrics_{sp}.json"), None, None),
        ("LLaVA-Med S2' (+CLIP Grad-CAM)", _load(res / "s1" / f"metrics_{sp}.json"), clip_loc, None),
        ("LLaVA-Med S3' (+Unc., flag v2)", _load(res / "s1" / f"metrics_{sp}_s3.json"), clip_loc,
         _load(res / "s3" / f"review_flag_v2_{sp}.json")),
        ("MAIRA-2 S0", _load(mai / "s0" / f"metrics_{sp}.json"), None, None),
        ("MAIRA-2 S2' (+RAD-DINO Grad-CAM)", _load(mai / "s0" / f"metrics_{sp}.json"), rad_loc, None),
        ("MAIRA-2 S3' (+Unc., flag v2)", _load(mai / "s0" / f"metrics_{sp}_s3.json"), rad_loc,
         _load(mai / "s3" / f"review_flag_v2_{sp}.json")),
    ]
    df = pipeline_rows(entries, {"primary": ecfg["mts"]["weights"], **ecfg["mts"]["sensitivity_weights"]})
    out = res / "ablation"
    df.to_csv(out / f"full_pipelines_{sp}.csv", index=False)
    cols = ["stage", "chexbert_micro_f1", "chexbert_macro_f1", "radgraph_f1", "hallucination_rate", "ece",
            "pointing_game", "smr", "aurc", "diagnostic", "reliability", "explainability", "mts_primary",
            "mts_equal", "mts_diagnostic_heavy", "explainability_center_prior", "mts_primary_center_prior"]
    md = (f"# Full pipelines ({sp}, DR-041)\n\nEach model's Grad-CAM head is trained on its own image encoder. "
          "`*_center_prior`: the same row if the heatmap were a content-free centred Gaussian.\n\n"
          + to_markdown(df[cols]) + "\n")
    (out / f"full_pipelines_{sp}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
