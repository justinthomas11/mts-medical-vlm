import pandas as pd

from src.evaluation.green_eval import build_pairs, shard, summarize


def test_build_pairs_uses_findings_and_common_patients():
    systems = {"A": {1: "FINDINGS: Clear lungs. IMPRESSION: Normal.", 2: "x"}, "B": {1: "Effusion.", 3: "y"}}
    refs = {1: "Lungs are clear.", 2: "Heart is normal."}
    pairs = build_pairs(systems, refs)
    assert pairs == [("A", 1, "Lungs are clear.", "Clear lungs."), ("B", 1, "Lungs are clear.", "Effusion.")]
    assert shard(list(range(5)), 1, 2) == [1, 3]


def test_summarize_pairs_patients():
    df = pd.DataFrame({"system": ["M", "M", "S", "S"], "uid": [1, 2, 1, 2], "green_score": [1.0, 0.5, 0.5, 0.0],
                       "matched_findings": [2, 1, 1, 0]})
    out = summarize(df, "M")
    assert out["n_patients"] == 2
    assert out["systems"]["M"]["green_mean"] == 0.75
    assert out["M_minus"]["S"]["delta"] == 0.5
