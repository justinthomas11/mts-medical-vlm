"""
CheXpert Plus external test cohorts (DR-048).

Licensed data (Stanford AIMI research-use agreement): this module only runs where the data may be (the user's
Kaggle session or machine). Everything it writes goes to a git-ignored folder; never commit its outputs.

Cohorts (rules fixed in DR-048 before any data was read):
  A (primary)   every `valid` study with a non-empty findings section and at least one frontal image
  B (secondary) 500 `train` studies with the same requirements, sampled uniformly with seed 42
One image per study: the first frontal image by sorted path. Reference = "FINDINGS: ...\nIMPRESSION: ..." (the IU
target_report format); indication = the clinical-history section if present, else empty. uids are 100000+i (A) and
200000+i (B), i over sorted study ids, so they never collide with IU uids.

fetch : read the report table and the PNG file indexes from Redivis (AIMI/chexpert_plus; REDIVIS_API_TOKEN must be
        set), build both cohorts, download only their images, write cohort_A.csv / cohort_B.csv (absolute paths).
label : CheXbert-label a cohort's reference reports -> labels CSV in the IU reference-label format.

Usage: python src/data/chexpert_plus.py fetch --out /kaggle/temp/chexpert_plus
       python src/data/chexpert_plus.py label --cohort /kaggle/temp/chexpert_plus/cohort_A.csv --out labels_A.csv
"""

import sys
from pathlib import Path, PurePosixPath

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
from typing import Dict

import numpy as np
import pandas as pd

REPORT_TABLE = "df_chexpert_plus_240401"
PNG_TABLES = {"valid": "PNG_valid", "train": "PNG_train"}
COLUMNS = ["path_to_image", "frontal_lateral", "split", "section_findings", "section_impression",
           "section_clinical_history"]
UID_BASE = {"A": 100000, "B": 200000}
SPLITS = ("train", "valid", "test")


def clean(text) -> str:
    if text is None or (isinstance(text, float) and text != text):
        return ""
    s = " ".join(str(text).split())
    return "" if s.lower() in ("none", "nan") else s


def study_of(path_to_image: str) -> str:
    """'train/patient1/study2/view1_frontal.jpg' -> 'train/patient1/study2'."""
    return str(PurePosixPath(path_to_image).parent)


def png_name(path_to_image: str) -> str:
    """Report-table image path -> file name in the PNG file index ('patient1/study2/view1_frontal.png')."""
    parts = PurePosixPath(path_to_image).parts
    if parts and parts[0] in SPLITS:
        parts = parts[1:]
    return str(PurePosixPath(*parts).with_suffix(".png"))


def target_report(findings: str, impression: str) -> str:
    return f"FINDINGS: {findings}" + (f"\nIMPRESSION: {impression}" if impression else "")


def eligible_studies(df: pd.DataFrame) -> pd.DataFrame:
    """One row per study with non-empty findings and >= 1 frontal image (first frontal by sorted path)."""
    d = df.copy()
    for c in ("section_findings", "section_impression", "section_clinical_history"):
        d[c] = d[c].map(clean)
    d = d[(d["frontal_lateral"].map(clean).str.lower() == "frontal") & (d["section_findings"] != "")]
    d = d.assign(study=d["path_to_image"].map(study_of)).sort_values("path_to_image")
    return d.drop_duplicates("study", keep="first").sort_values("study").reset_index(drop=True)


def _cohort(rows: pd.DataFrame, name: str) -> pd.DataFrame:
    rows = rows.sort_values("study").reset_index(drop=True)
    return pd.DataFrame({
        "uid": UID_BASE[name] + np.arange(len(rows)), "cohort": name, "study": rows["study"],
        "source_split": rows["split"].map(clean), "path_to_image": rows["path_to_image"],
        "file_name": rows["path_to_image"].map(png_name),
        "clean_indication": rows["section_clinical_history"], "clean_findings": rows["section_findings"],
        "clean_impression": rows["section_impression"],
        "target_report": [target_report(f, i) for f, i in zip(rows["section_findings"], rows["section_impression"])]})


def build_cohorts(df: pd.DataFrame, n_train: int = 500, seed: int = 42) -> Dict[str, pd.DataFrame]:
    splits = set(df["split"].map(clean))
    if not {"train", "valid"} <= splits:
        raise ValueError(f"expected 'train' and 'valid' in the split column, found {sorted(splits)}")
    studies = eligible_studies(df)
    valid = studies[studies["split"].map(clean) == "valid"]
    train = studies[studies["split"].map(clean) == "train"].reset_index(drop=True)
    if len(train) < n_train:
        raise ValueError(f"only {len(train)} eligible train studies (< {n_train})")
    pick = np.sort(np.random.default_rng(seed).choice(len(train), n_train, replace=False))
    return {"A": _cohort(valid, "A"), "B": _cohort(train.iloc[pick], "B")}


def _redivis_file(table, file_id: str):
    import redivis

    try:
        return redivis.file(file_id)
    except Exception:
        return table.file(file_id)


def fetch(out: Path, n_train: int, seed: int) -> None:
    import redivis
    from PIL import Image

    ds = redivis.organization("AIMI").dataset("chexpert_plus")
    t = ds.table(REPORT_TABLE)
    try:
        df = t.to_pandas_dataframe(variables=COLUMNS)
    except TypeError:
        df = t.to_pandas_dataframe()[COLUMNS]
    df = df.astype(object).where(df.notna(), None)
    print(f"report table: {len(df)} image rows; split values {sorted(set(df['split'].map(clean)))}", flush=True)
    cohorts = build_cohorts(df, n_train, seed)
    summary = {}
    for name, c in cohorts.items():
        split = c["source_split"].iloc[0]
        index = ds.table(PNG_TABLES[split]).to_pandas_dataframe()
        ids = index.set_index("file_name")["file_id"].astype(str)
        missing = sorted(set(c["file_name"]) - set(ids.index))
        if missing:
            raise SystemExit(f"cohort {name}: {len(missing)} images not in {PNG_TABLES[split]}, e.g. {missing[:3]}")
        paths = []
        for i, fname in enumerate(c["file_name"]):
            dest = out / "images" / name / PurePosixPath(fname).parent
            target = dest / PurePosixPath(fname).name
            if not target.exists():
                dest.mkdir(parents=True, exist_ok=True)
                _redivis_file(ds.table(PNG_TABLES[split]), ids[fname]).download(str(dest))
            if not target.exists():
                raise SystemExit(f"download of {fname} did not produce {target}")
            paths.append(str(target.resolve()))
            if i % 100 == 0:
                print(f"  cohort {name}: {i + 1}/{len(c)} images", flush=True)
        c = c.assign(primary_image_filename=paths)
        Image.open(paths[0]).verify()
        c.to_csv(out / f"cohort_{name}.csv", index=False)
        summary[name] = {"n_studies": int(len(c)), "source_split": split,
                         "with_indication": int((c["clean_indication"] != "").sum()),
                         "with_impression": int((c["clean_impression"] != "").sum())}
        print(f"cohort {name}: {summary[name]}", flush=True)
    (out / "cohort_summary.json").write_text(json.dumps(summary, indent=2))


def label(cohort: Path, out: Path) -> None:
    from src.evaluation.chexbert_scorer import CheXbertLabeler
    from src.pipeline.common import load_configs

    _, ecfg = load_configs()
    c = pd.read_csv(cohort, keep_default_na=False)
    labels = CheXbertLabeler(batch_size=ecfg["evaluation"]["batch_size"]).label_frame(c["target_report"].tolist(),
                                                                                       ids=c["uid"])
    labels.insert(1, "split", "test")
    labels.to_csv(out, index=False)
    print(f"{out}: {len(labels)} reference label rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["fetch", "label"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cohort", type=Path)
    ap.add_argument("--n-train", type=int, default=500)
    args = ap.parse_args()
    if args.action == "fetch":
        from src.pipeline.common import load_configs

        args.out.mkdir(parents=True, exist_ok=True)
        fetch(args.out, args.n_train, load_configs()[0]["project"]["seed"])
    else:
        label(args.cohort, args.out)


if __name__ == "__main__":
    main()
