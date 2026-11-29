import pandas as pd

from src.evaluation.reader_study import build_sheet, display_text, sample_cases, score


def _test():
    return pd.DataFrame({"uid": list(range(1, 11)), "is_abnormal": [1] * 5 + [0] * 5,
                         "clean_indication": ["cough"] * 10})


def test_sample_is_stratified_and_reproducible():
    t = _test()
    a = sample_cases(t, 2, 3, seed=42)
    assert a == sample_cases(t, 2, 3, seed=42)
    assert sum(u <= 5 for u in a) == 2 and len(set(a)) == 5


def test_display_text_uses_findings_and_hides_tags():
    assert display_text("FINDINGS: Clear [REDACTED] lungs. IMPRESSION: Normal.") == "Clear ___ lungs."
    assert display_text("IMPRESSION: Normal.") == "IMPRESSION: Normal."


def test_build_and_score_round_trip():
    t = _test()
    gens = {s: {u: f"{s} report {u}" for u in t["uid"]} for s in ("MAIRA-2", "S1", "copy")}
    sheet, key = build_sheet([1, 6], t, gens)
    assert len(sheet) == 6 and set(sheet["report"]) == {"A", "B", "C"}
    assert "MAIRA-2" not in " ".join(sheet.columns)
    m = sheet.merge(key, on=["case", "report"])
    sheet["acceptability"] = [5 if s == "MAIRA-2" else 2 for s in m["system"]]
    sheet["false_findings"], sheet["missed_findings"] = 0, 1
    res = score(sheet, key)
    assert res["n_cases_rated"] == 2
    assert res["MAIRA-2_minus"]["S1"]["acceptability"]["delta"] == 3.0
