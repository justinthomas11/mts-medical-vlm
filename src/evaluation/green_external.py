"""
Pools the CheXpert Plus GREEN scores of cohorts A and B (DR-053) and compares MAIRA-2 with each system
(paired patient bootstrap, B = 2,000, seed 42, via green_eval.summarize).

Input (git-ignored, from the Kaggle evidence/GREEN notebook): results_chexpert/green_{A,B}/green/green_test_shard0.csv
Output (aggregates only): results_chexpert/summary/green_pooled.json
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json

import pandas as pd

from src.evaluation.green_eval import summarize

N_SYSTEMS, COHORT_SIZE = 5, {"A": 62, "B": 500}


def main():
    root = PROJECT_ROOT / "results_chexpert"
    parts = {}
    for c, n in COHORT_SIZE.items():
        d = pd.concat([pd.read_csv(f) for f in sorted((root / f"green_{c}" / "green").glob("green_test_shard[0-9].csv"))])
        d = d.drop_duplicates(["system", "uid"])
        assert len(d) == N_SYSTEMS * n, f"cohort {c}: {len(d)} pairs, expected {N_SYSTEMS * n}"
        parts[c] = d
    out = {"spec": "DR-053", "model": "StanfordAIMI/GREEN-radllama2-7b", "reference": "CheXpert Plus findings section",
           "pooled": summarize(pd.concat(parts.values()), "MAIRA-2"),
           "per_cohort_mean": {c: d.groupby("system")["green_score"].mean().round(4).to_dict() for c, d in parts.items()}}
    (root / "summary" / "green_pooled.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
