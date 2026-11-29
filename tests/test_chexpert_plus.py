import pandas as pd
import pytest

from src.data.chexpert_plus import build_cohorts, clean, eligible_studies, png_name, study_of, target_report


def _rows():
    rows = []
    for split, n in (("valid", 3), ("train", 8)):
        for p in range(n):
            base = f"{split}/patient{p:05d}/study1"
            findings = "" if p == 0 else f"Finding {split} {p}."
            for view, fl in (("view2_frontal.jpg", "Frontal"), ("view1_frontal.jpg", "Frontal"), ("view3_lateral.jpg", "Lateral")):
                rows.append({"path_to_image": f"{base}/{view}", "frontal_lateral": fl, "split": split,
                             "section_findings": findings, "section_impression": None if p == 1 else "Impr.",
                             "section_clinical_history": "  Cough  " if p == 2 else None})
    return pd.DataFrame(rows)


def test_paths_and_text():
    assert study_of("train/patient1/study2/view1_frontal.jpg") == "train/patient1/study2"
    assert png_name("train/patient1/study2/view1_frontal.jpg") == "patient1/study2/view1_frontal.png"
    assert png_name("patient1/study2/view1_frontal.png") == "patient1/study2/view1_frontal.png"
    assert clean("  a \n b ") == "a b" and clean(None) == "" and clean(float("nan")) == "" and clean("None") == ""
    assert target_report("F.", "") == "FINDINGS: F." and target_report("F.", "I.") == "FINDINGS: F.\nIMPRESSION: I."


def test_eligible_keeps_first_frontal_with_findings():
    e = eligible_studies(_rows())
    assert len(e) == 2 + 7                                    # patient00000 has no findings
    assert all(e["path_to_image"].str.endswith("view1_frontal.jpg"))


def test_cohorts_are_reproducible_and_disjoint_from_iu_uids():
    a = build_cohorts(_rows(), n_train=4, seed=42)
    b = build_cohorts(_rows(), n_train=4, seed=42)
    assert a["B"]["study"].tolist() == b["B"]["study"].tolist()
    assert len(a["A"]) == 2 and len(a["B"]) == 4
    assert a["A"]["uid"].min() == 100000 and a["B"]["uid"].min() == 200000
    assert set(a["A"]["source_split"]) == {"valid"} and set(a["B"]["source_split"]) == {"train"}
    row = a["A"].set_index("study").loc["valid/patient00002/study1"]
    assert row["clean_indication"] == "Cough" and row["target_report"].startswith("FINDINGS: Finding valid 2.")
    with pytest.raises(ValueError):
        build_cohorts(_rows(), n_train=50)


def test_external_cohort_adapter(tmp_path, monkeypatch):
    from src.pipeline.common import load_benchmark, load_configs, load_reference_labels

    dcfg, ecfg = load_configs()
    cohort = pd.DataFrame({"uid": [100000, 100001], "clean_indication": ["", "Cough"],
                           "target_report": ["FINDINGS: a.", "FINDINGS: b."],
                           "primary_image_filename": [str(tmp_path / "x.png")] * 2})
    cohort.to_csv(tmp_path / "c.csv", index=False)
    labels = pd.read_csv(ecfg_labels(ecfg)).head(0)
    labels = pd.concat([labels, pd.DataFrame({"uid": [100000, 100001], "split": "test"})]).fillna(0)
    labels.to_csv(tmp_path / "l.csv", index=False)
    monkeypatch.setenv("MTS_EXTERNAL_COHORT", str(tmp_path / "c.csv"))
    monkeypatch.setenv("MTS_EXTERNAL_LABELS", str(tmp_path / "l.csv"))
    df = load_benchmark(dcfg)
    assert set(df["split"]) == {"train", "test"} and (df["split"] == "train").sum() == 2566
    assert df.loc[df["split"] == "test", "uid"].tolist() == [100000, 100001]
    assert {100000, 100001} <= set(load_reference_labels(ecfg)["uid"])


def ecfg_labels(ecfg):
    from src.pipeline.common import path

    return path(ecfg["paths"]["reference_labels_csv"])
