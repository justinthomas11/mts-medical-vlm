"""
Paired IU X-Ray localization statistics (DR-039): Grad-CAM with the RAD-DINO-MAIRA-2 head vs the CLIP head,
and each vs the content-free centre prior, on the same (patient, condition) pairs.

Patients are resampled (all pairs of a patient move together; B = 2,000, seed 42), as in
external_localization_stats.paired_image_bootstrap. Subsets: all pairs, and per target condition.

Output: results/s2/localization_<split>_encoder_stats.json
Usage:  python src/evaluation/localization_stats.py --split test
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json

import pandas as pd

from src.evaluation.external_localization_stats import paired_image_bootstrap


def paired_table(clip: pd.DataFrame, rad: pd.DataFrame) -> pd.DataFrame:
    """One row per (uid, condition) with hit columns clip, raddino, prior; raises if the pairs differ."""
    keys = ["uid", "condition"]
    a = clip[keys + ["hit", "prior_hit"]].rename(columns={"hit": "clip", "prior_hit": "prior"})
    b = rad[keys + ["hit", "prior_hit"]].rename(columns={"hit": "raddino", "prior_hit": "prior_b"})
    m = a.merge(b, on=keys, how="outer", indicator=True)
    if (m["_merge"] != "both").any() or (m["prior"] != m["prior_b"]).any():
        raise ValueError("the two localization files do not cover the same pairs and masks")
    m = m.drop(columns=["_merge", "prior_b"]).rename(columns={"uid": "image"})
    return m.astype({"clip": float, "raddino": float, "prior": float})


def main():
    from src.pipeline.common import load_configs, path

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--tag", default="camhidden")
    args = ap.parse_args()
    _, ecfg = load_configs()
    d = path(ecfg["paths"]["results_dir"]) / "s2"
    wide = paired_table(pd.read_csv(d / f"localization_{args.split}_{args.tag}.csv"),
                        pd.read_csv(d / f"localization_{args.split}_{args.tag}_raddino.csv"))
    subsets = {"all_pairs": wide, **{c: g for c, g in wide.groupby("condition")}}
    out = {"split": args.split, "cam": args.tag, "bootstrap": "patients resampled, B=2000, seed 42", "subsets": {}}
    for name, sub in subsets.items():
        sub = sub.reset_index(drop=True)
        out["subsets"][name] = {
            "n_pairs": int(len(sub)),
            "pointing_game": {m: float(sub[m].mean()) for m in ("raddino", "clip", "prior")},
            "raddino_minus_clip": paired_image_bootstrap(sub, "raddino", "clip"),
            "raddino_minus_prior": paired_image_bootstrap(sub, "raddino", "prior"),
            "clip_minus_prior": paired_image_bootstrap(sub, "clip", "prior"),
        }
    (d / f"localization_{args.split}_encoder_stats.json").write_text(json.dumps(out, indent=2))
    for name, s in out["subsets"].items():
        print(f"{name:28s} n={s['n_pairs']:3d}", {k: round(v, 3) for k, v in s["pointing_game"].items()})
        for c in ("raddino_minus_clip", "raddino_minus_prior", "clip_minus_prior"):
            r = s[c]
            print(f"   {c:20s} {r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p={r['p_value']:.3f}")


if __name__ == "__main__":
    main()
