"""
Paired NIH box comparison of the two Grad-CAM encoders (DR-039): RAD-DINO-MAIRA-2 head vs CLIP head, both with
the hidden-layer CAM and the same 984 boxes, plus each vs the content-free centre prior.

Boxes are aligned by (image, nih_label, mask_area_fraction) in file order; images are resampled
(paired_image_bootstrap, B = 2,000, seed 42). Subsets: all boxes, excluding cardiomegaly, and per NIH label.

Output: results/external/nih_bbox_encoder_stats.json
Usage:  python src/evaluation/external_encoder_stats.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json

import pandas as pd

from src.evaluation.external_localization_stats import paired_image_bootstrap

KEYS = ["image", "nih_label", "mask_area_fraction"]


def _method(df: pd.DataFrame, method: str) -> pd.DataFrame:
    return df[df["method"] == method].reset_index(drop=True)


def paired_boxes(clip: pd.DataFrame, rad: pd.DataFrame, cam: str = "gradcam_hidden") -> pd.DataFrame:
    """One row per box with columns image, nih_label, clip, raddino, prior; raises if the boxes differ."""
    a, b, p = _method(clip, cam), _method(rad, cam), _method(clip, "center_prior")
    if not (len(a) == len(b) == len(p)) or not (a[KEYS].equals(b[KEYS]) and a[KEYS].equals(p[KEYS])):
        raise ValueError("the two localization files do not cover the same boxes in the same order")
    return pd.DataFrame({"image": a["image"], "nih_label": a["nih_label"], "clip": a["hit"].astype(float),
                         "raddino": b["hit"].astype(float), "prior": p["hit"].astype(float)})


def main():
    from src.pipeline.common import load_configs, path

    _, ecfg = load_configs()
    d = path(ecfg["paths"]["results_dir"]) / "external"
    wide = paired_boxes(pd.read_csv(d / "nih_bbox_localization.csv"),
                        pd.read_csv(d / "nih_bbox_localization_raddino.csv"))
    subsets = {"all_boxes": wide, "excluding_cardiomegaly": wide[wide["nih_label"] != "Cardiomegaly"],
               **{lab: g for lab, g in wide.groupby("nih_label")}}
    out = {"cam": "gradcam_hidden", "bootstrap": "images resampled, B=2000, seed 42", "subsets": {}}
    for name, sub in subsets.items():
        sub = sub.reset_index(drop=True)
        out["subsets"][name] = {
            "n_boxes": int(len(sub)),
            "pointing_game": {m: float(sub[m].mean()) for m in ("raddino", "clip", "prior")},
            "raddino_minus_clip": paired_image_bootstrap(sub, "raddino", "clip"),
            "raddino_minus_prior": paired_image_bootstrap(sub, "raddino", "prior"),
        }
    (d / "nih_bbox_encoder_stats.json").write_text(json.dumps(out, indent=2))
    for name, s in out["subsets"].items():
        print(f"{name:24s} n={s['n_boxes']:4d}", {k: round(v, 3) for k, v in s["pointing_game"].items()})
        for c in ("raddino_minus_clip", "raddino_minus_prior"):
            r = s[c]
            print(f"   {c:20s} {r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p={r['p_value']:.3f}")


if __name__ == "__main__":
    main()
