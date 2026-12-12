"""
Robustness of the MTS ranking to its weights (DR-052): 10,000 flat-Dirichlet weight vectors over (D, R, E), seed 42,
on the full-pipeline rows; share of draws each row ranks first and its mean rank. Repeated with E from the centred
prior for the Grad-CAM rows. Output: results/ablation/mts_weight_robustness.json
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json

import numpy as np
import pandas as pd

N_DRAWS = 10_000


def rank_shares(components: np.ndarray, names, n: int = N_DRAWS, seed: int = 42) -> dict:
    """components: (systems, 3) in D, R, E order."""
    w = np.random.default_rng(seed).dirichlet(np.ones(3), size=n)
    mts = w @ components.T                               # (n, systems)
    ranks = (-mts).argsort(1).argsort(1) + 1
    return {s: {"share_first": float((ranks[:, i] == 1).mean()), "mean_rank": float(ranks[:, i].mean())}
            for i, s in enumerate(names)}


def main():
    df = pd.read_csv(PROJECT_ROOT / "results/ablation/full_pipelines_test.csv")
    comp = df[["diagnostic", "reliability", "explainability"]].to_numpy(float)
    out = {"spec": "DR-052", "n_draws": N_DRAWS, "seed": 42, "primary": rank_shares(comp, df["stage"])}
    prior = df["explainability_center_prior"].notna()
    comp_p = comp.copy()
    comp_p[prior.to_numpy(), 2] = df.loc[prior, "explainability_center_prior"]
    out["centre_prior_E"] = rank_shares(comp_p, df["stage"])
    for k in ("primary", "centre_prior_E"):
        print(f"\n{k}")
        for s, v in sorted(out[k].items(), key=lambda kv: kv[1]["mean_rank"]):
            print(f"  {s:34s} first {v['share_first']:.3f}  mean rank {v['mean_rank']:.2f}")
    (PROJECT_ROOT / "results/ablation/mts_weight_robustness.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
