"""
Blinded radiologist reader study (DR-047).

build : samples 50 test patients (seed 42; 25 abnormal / 25 normal by the curated IU tag), and for each writes
        the reports of MAIRA-2, LLaVA-Med S1 and copy-top-1 (RAD-DINO) in a per-patient random order labelled
        A/B/C. Each report shows its findings section (the whole text if that is empty), with anonymization
        tags replaced by "___" so copied IU text is not recognisable by its tags. The reader sees the frontal
        image and the indication, never the reference report.
        Writes the reader package (sheet .xlsx + images + instructions) to --out (outside the repo) and the
        letter-to-system key to results/reader_study/key.csv.
score : reads the filled sheet and the key; per-system means and MAIRA-2 minus each system (case bootstrap).

Usage: python src/evaluation/reader_study.py build --out "../Radiologist_Review"
       python src/evaluation/reader_study.py score --sheet "../Radiologist_Review/reading_sheet.xlsx"
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import re
import shutil
from typing import Dict, List

import numpy as np
import pandas as pd

SYSTEMS = {"MAIRA-2": "results_maira2/s0/generations_test.jsonl",
           "LLaVA-Med S1": "results/s1/generations_test.jsonl",
           "copy top-1 (RAD-DINO)": "results/baselines/generations_test_retrieval_top1_rag_raddino.jsonl"}
LETTERS = "ABC"
RATING_COLS = ["false_findings", "missed_findings", "acceptability"]
TAG = re.compile(r"\[[A-Z_]+\]")


def display_text(report: str) -> str:
    from src.evaluation.findings_only_eval import findings_section

    text = findings_section(report).strip() or report.strip()
    return TAG.sub("___", text)


def sample_cases(test: pd.DataFrame, n_abnormal: int = 25, n_normal: int = 25, seed: int = 42) -> List[int]:
    rng = np.random.default_rng(seed)
    abn = sorted(test.loc[test["is_abnormal"] == 1, "uid"])
    nor = sorted(test.loc[test["is_abnormal"] == 0, "uid"])
    picked = list(rng.choice(abn, n_abnormal, replace=False)) + list(rng.choice(nor, n_normal, replace=False))
    return [int(u) for u in rng.permutation(picked)]


def build_sheet(cases: List[int], test: pd.DataFrame, gens: Dict[str, Dict[int, str]], seed: int = 42):
    rng = np.random.default_rng(seed + 1)
    info = test.set_index("uid")
    sheet, key = [], []
    names = list(gens)
    for i, uid in enumerate(cases, start=1):
        order = rng.permutation(len(names))
        for letter, j in zip(LETTERS, order):
            sheet.append({"case": i, "image_file": f"case_{i:02d}.png",
                          "indication": str(info.loc[uid, "clean_indication"] or ""), "report": letter,
                          "report_text": display_text(gens[names[j]][uid]),
                          **{c: None for c in RATING_COLS}, "comments": None})
            key.append({"case": i, "uid": uid, "report": letter, "system": names[j]})
    return pd.DataFrame(sheet), pd.DataFrame(key)


def score(sheet: pd.DataFrame, key: pd.DataFrame, target: str = "MAIRA-2", n_boot: int = 2000, seed: int = 42) -> Dict:
    df = sheet.merge(key, on=["case", "report"], validate="one_to_one")
    df = df.dropna(subset=RATING_COLS, how="all")
    out = {"n_cases_rated": int(df["case"].nunique()), "systems": {}, f"{target}_minus": {}}
    for s, g in df.groupby("system"):
        out["systems"][s] = {c: float(pd.to_numeric(g[c]).mean()) for c in RATING_COLS}
    rng = np.random.default_rng(seed)
    for c in RATING_COLS:
        wide = df.pivot(index="case", columns="system", values=c).apply(pd.to_numeric).dropna()
        idx = rng.integers(0, len(wide), size=(n_boot, len(wide)))
        for s in wide.columns:
            if s == target:
                continue
            d = wide[target].to_numpy() - wide[s].to_numpy()
            boots = d[idx].mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
            out[f"{target}_minus"].setdefault(s, {})[c] = {"delta": float(d.mean()), "ci95": [float(lo), float(hi)],
                                                          "p_value": float(min(p, 1.0)), "n_cases": int(len(wide))}
    return out


INSTRUCTIONS = """READER STUDY - chest X-ray report quality (research use only)

You will see 50 chest X-rays (frontal view) with the clinical indication, and three draft reports per image
(A, B, C). The reports come from different automatic systems in a random order; please judge each on its own.
Use reading_sheet.xlsx: one row per report. "___" marks text removed for anonymisation.

For each report, fill in:
  false_findings   number of clinically significant findings stated in the report that are NOT on the image
  missed_findings  number of clinically significant findings on the image that the report does NOT mention
  acceptability    1 = unusable, 2 = major edits needed, 3 = moderate edits, 4 = minor edits, 5 = could be signed as is
  comments         optional

Judge only the findings described (not style or length). Please do not look up the original reports.
Expected time: about 2-3 hours. Thank you!
"""


def main():
    from src.evaluation.evaluate_stage import load_generations
    from src.pipeline.common import load_configs, path

    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "score"])
    ap.add_argument("--out", default="../Radiologist_Review")
    ap.add_argument("--sheet", default="../Radiologist_Review/reading_sheet.xlsx")
    args = ap.parse_args()
    dcfg, ecfg = load_configs()
    seed = dcfg["project"]["seed"]
    rdir = path(ecfg["paths"]["results_dir"]) / "reader_study"
    rdir.mkdir(parents=True, exist_ok=True)

    if args.action == "build":
        proc = pd.read_csv(path(dcfg["paths"]["processed_master_csv"]))
        test = proc[proc["split"] == "test"]
        gens = {s: {r["uid"]: r["generated_report"] for r in load_generations(path(p))} for s, p in SYSTEMS.items()}
        cases = sample_cases(test, seed=seed)
        sheet, key = build_sheet(cases, test, gens, seed=seed)
        out = (PROJECT_ROOT / args.out).resolve()
        if str(out).startswith(str(PROJECT_ROOT.resolve())):
            raise SystemExit("--out must be outside the repository (images must not be committed)")
        (out / "images").mkdir(parents=True, exist_ok=True)
        info = test.set_index("uid")
        for i, uid in enumerate(cases, start=1):
            shutil.copy(path(dcfg["paths"]["raw_images_dir"]) / info.loc[uid, "primary_image_filename"],
                        out / "images" / f"case_{i:02d}.png")
        sheet.to_excel(out / "reading_sheet.xlsx", index=False)
        (out / "INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
        key.to_csv(rdir / "key.csv", index=False)
        sheet.drop(columns=RATING_COLS + ["comments"]).to_csv(rdir / "reading_sheet_blank.csv", index=False)
        print(f"{len(cases)} cases, {len(sheet)} reports -> {out}; key -> {rdir / 'key.csv'}")
    else:
        sheet = pd.read_excel(args.sheet) if args.sheet.endswith(".xlsx") else pd.read_csv(args.sheet)
        res = score(sheet, pd.read_csv(rdir / "key.csv"))
        (rdir / "reader_study_results.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
