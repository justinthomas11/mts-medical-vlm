"""
Localization of MAIRA-2's own grounded report sentences against NIH radiologist boxes (DR-044).

Rules fixed before any grounded output was seen:
- A sentence MENTIONS an NIH finding if it matches that finding's pattern below and is not negated
  ("no ...", "without", "negative for", "no evidence of", "resolved", "free of").
- A GT box is HIT if the centre of at least one box attached to a mentioning sentence lies inside it
  (original pixel coordinates). A finding that is not mentioned, or mentioned without a box, is a miss, so
  the hit rate also charges the report for missing the finding.
- Secondary: `hit_any_sentence` uses the boxes of every grounded sentence (finding-agnostic, comparable to a
  heatmap peak), and `mentioned` is the share of boxes whose finding the report mentions with a box.
- Rows follow the order of eval_external_localization (images sorted, boxes in file order), so they pair
  one-to-one with the Grad-CAM and centre-prior rows of nih_bbox_localization*.csv.

Outputs: results/external/maira2_grounded_boxes.csv and maira2_grounded_stats.json
Usage:   python src/evaluation/grounded_localization.py          (needs BBox_List_2017.csv; Kaggle)
         python src/evaluation/grounded_localization.py --stats-only   (from the committed per-box CSV)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import re
from typing import Dict, List, Sequence, Tuple

import pandas as pd

PATTERNS: Dict[str, str] = {
    "Cardiomegaly": r"cardiomegaly|enlarged (cardiac|heart)|heart (size )?is enlarged|cardiac (silhouette )?(is )?enlarge|cardiac enlargement",
    "Effusion": r"effusion",
    "Atelectasis": r"atelecta",
    "Pneumothorax": r"pneumothora",
    "Infiltrate": r"opacit|infiltrat|consolidat|airspace disease",
    "Pneumonia": r"pneumonia|consolidat|opacit|infiltrat|airspace disease",
    "Mass": r"mass|lesion|nodul",
    "Nodule": r"nodul|lesion|mass",
}
NEGATION = re.compile(r"^\s*no\b|\bwithout\b|\bnegative for\b|\bno evidence of\b|\bresolved\b|\bfree of\b|\bno (new|focal|large|definite|acute)\b")

Box = Sequence[float]


def parse_status(record: Dict) -> str:
    """Stored status, or (runs before it was stored) derived from the raw text: an unclosed <obj> phrase
    means the report was cut off and its tail dropped ("trimmed")."""
    if "parse_status" in record:
        return record["parse_status"]
    if not record.get("sentences"):
        return "failed"
    t = record.get("text", "")
    return "ok" if t.count("<obj>") == t.count("</obj>") else "trimmed"


def mentions(sentence: str, nih_label: str) -> bool:
    s = sentence.lower()
    return bool(re.search(PATTERNS[nih_label], s)) and not NEGATION.search(s)


def to_pixels(box: Box, width: int, height: int) -> Tuple[float, float, float, float]:
    """Boxes from the processor are in original pixels; if all values are <= 1 they are normalised."""
    x0, y0, x1, y1 = box
    if max(x0, y0, x1, y1) <= 1.0 + 1e-6:
        return x0 * width, y0 * height, x1 * width, y1 * height
    return x0, y0, x1, y1


def centre_in(box: Box, gt: Tuple[float, float, float, float]) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x, y, w, h = gt
    return x <= cx <= x + w and y <= cy <= y + h


def score_box(sentences: List, gt: Tuple[float, float, float, float], nih_label: str, width: int, height: int) -> Dict:
    matched, every = [], []
    for sentence, boxes in sentences:
        px = [to_pixels(b, width, height) for b in (boxes or [])]
        every += px
        if mentions(sentence, nih_label):
            matched += px
    return {"mentioned": bool(matched), "hit": any(centre_in(b, gt) for b in matched),
            "hit_any_sentence": any(centre_in(b, gt) for b in every), "n_report_boxes": len(every)}


def per_box_table(boxes: pd.DataFrame, reports: Dict[str, Dict]) -> pd.DataFrame:
    rows = []
    for name in sorted(boxes["image"].unique()):
        rep = reports.get(name)
        for _, b in boxes[boxes["image"] == name].iterrows():
            base = {"image": name, "nih_label": b["label"]}
            if rep is None:
                rows.append({**base, "mentioned": False, "hit": False, "hit_any_sentence": False, "n_report_boxes": 0,
                             "missing_report": True})
                continue
            rows.append({**base, **score_box(rep["sentences"], (b["x"], b["y"], b["w"], b["h"]), b["label"],
                                             rep["width"], rep["height"]), "missing_report": False})
    return pd.DataFrame(rows)


def attach_heatmap_hits(grounded: pd.DataFrame, rad: pd.DataFrame) -> pd.DataFrame:
    """Adds the RAD-DINO hidden-layer Grad-CAM and centre-prior hits of the same boxes (same row order)."""
    g = grounded.reset_index(drop=True)
    out = g.copy()
    for method, col in (("gradcam_hidden", "raddino_gradcam"), ("center_prior", "center_prior")):
        m = rad[rad["method"] == method].reset_index(drop=True)
        if len(m) != len(g) or not (m["image"].equals(g["image"]) and m["nih_label"].equals(g["nih_label"])):
            raise ValueError("grounded rows do not align with the Grad-CAM rows")
        out[col] = m["hit"].astype(bool)
    return out


def stats(table: pd.DataFrame) -> Dict:
    from src.evaluation.external_localization_stats import paired_image_bootstrap

    w = table.assign(grounded=table["hit"].astype(float), grounded_any=table["hit_any_sentence"].astype(float),
                     raddino=table["raddino_gradcam"].astype(float), prior=table["center_prior"].astype(float))
    subsets = {"all_boxes": w, "excluding_cardiomegaly": w[w["nih_label"] != "Cardiomegaly"],
               **{lab: g for lab, g in w.groupby("nih_label")}}
    out = {"bootstrap": "images resampled, B=2000, seed 42", "subsets": {}}
    for name, sub in subsets.items():
        sub = sub.reset_index(drop=True)
        out["subsets"][name] = {
            "n_boxes": int(len(sub)),
            "rates": {"grounded_hit": float(sub["grounded"].mean()), "grounded_any_sentence": float(sub["grounded_any"].mean()),
                      "mentioned_with_box": float(sub["mentioned"].mean()), "raddino_gradcam": float(sub["raddino"].mean()),
                      "center_prior": float(sub["prior"].mean())},
            "grounded_minus_raddino": paired_image_bootstrap(sub, "grounded", "raddino"),
            "grounded_minus_prior": paired_image_bootstrap(sub, "grounded", "prior"),
            "grounded_any_minus_raddino": paired_image_bootstrap(sub, "grounded_any", "raddino"),
        }
    return out


def main():
    from src.pipeline.common import load_configs, path
    from src.pipeline.eval_external_localization import NIH_TO_HEAD

    ap = argparse.ArgumentParser()
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()
    dcfg, ecfg = load_configs()
    d = path(ecfg["paths"]["results_dir"]) / "external"
    if args.stats_only:
        table = pd.read_csv(d / "maira2_grounded_boxes.csv")
    else:
        boxes = pd.read_csv(path(dcfg["paths"]["nih_bbox_dir"]) / "BBox_List_2017.csv").iloc[:, :6]
        boxes.columns = ["image", "label", "x", "y", "w", "h"]
        boxes = boxes[boxes["label"].isin(NIH_TO_HEAD)]
        reports = {}
        for line in (d / "maira2_grounded_nih.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                reports[r["image"]] = r
        table = attach_heatmap_hits(per_box_table(boxes, reports), pd.read_csv(d / "nih_bbox_localization_raddino.csv"))
        table.to_csv(d / "maira2_grounded_boxes.csv", index=False)
    out = stats(table)
    out["n_missing_reports"] = int(table["missing_report"].sum())
    gpath = d / "maira2_grounded_nih.jsonl"
    if gpath.exists():   # how many reports needed the truncated-phrase fallback (DR-044 amendment)
        status = [parse_status(json.loads(l)) for l in gpath.read_text(encoding="utf-8").splitlines() if l.strip()]
        out["parse_status_counts"] = {k: status.count(k) for k in ("ok", "trimmed", "failed")}
    (d / "maira2_grounded_stats.json").write_text(json.dumps(out, indent=2))
    for name, s in out["subsets"].items():
        print(f"{name:24s} n={s['n_boxes']:4d}", {k: round(v, 3) for k, v in s["rates"].items()})
        r = s["grounded_minus_raddino"]
        print(f"   grounded - raddino {r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p={r['p_value']:.3f}")


if __name__ == "__main__":
    main()
