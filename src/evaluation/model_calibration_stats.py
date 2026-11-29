"""
Calibration effect of the S3 uncertainty layer on a second base model (DR-038 a): ECE with per-label
CheXbert agreement of the 5 samples with the greedy report, minus ECE with no stated confidence (1.0),
exactly as bootstrap_ci.py does for LLaVA-Med S3 vs S1 (patients resampled, B = 2,000, seed 42).

Output: <model-dir>/calibration_<split>.json
Usage:  python src/evaluation/model_calibration_stats.py --model-dir results_maira2 --split test
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json

import numpy as np
import pandas as pd

from src.evaluation.bootstrap_ci import _labels_frame, compare_calibration


def sample_agreement(samples: pd.DataFrame, greedy: np.ndarray, uids) -> np.ndarray:
    """(N, 14) share of samples whose CheXbert label equals the greedy report's label."""
    k = int(samples["sample"].max()) + 1
    stack = np.stack([_labels_frame(samples[samples["sample"] == j], uids) for j in range(k)], axis=1)
    return (stack == greedy[:, None, :]).mean(axis=1)


def main():
    from src.pipeline.common import labels_for, load_configs, load_reference_labels, path

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    dcfg, ecfg = load_configs()
    seed = dcfg["project"]["seed"]
    d = path(args.model_dir) / "s0"
    greedy_df = pd.read_csv(d / f"chexbert_generated_{args.split}_s3.csv")
    uids = sorted(greedy_df["uid"])
    y = labels_for(load_reference_labels(ecfg), uids)
    greedy = _labels_frame(greedy_df, uids)
    agree = sample_agreement(pd.read_csv(d / f"chexbert_samples_{args.split}_s3.csv"), greedy, uids)
    out = {"split": args.split, "n_patients": len(uids), "n_boot": args.n_boot, "seed": seed,
           "convention": "delta = ECE(sample agreement) minus ECE(confidence 1.0)",
           "agreement_minus_none": compare_calibration(greedy == y, agree, np.ones_like(agree),
                                                       ecfg["evaluation"]["ece_bins"], args.n_boot, seed)}
    r = out["agreement_minus_none"]["ece"]
    print(f"ECE delta={r['delta']:+.4f} CI95=[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] p={r['p_value']:.3f}")
    p = path(args.model_dir) / f"calibration_{args.split}.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved {p}")


if __name__ == "__main__":
    main()
