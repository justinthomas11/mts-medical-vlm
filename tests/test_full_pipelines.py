import math

from src.evaluation.build_full_pipelines import pipeline_rows

W = {"primary": {"diagnostic": 0.4, "reliability": 0.3, "explainability": 0.3}}


def _m():
    return {"n_reports": 10, "lexical": {"bleu_1": 0.1, "bleu_4": 0.01, "rouge_l": 0.2},
            "clinical": {"micro_14": {"f1": 0.4}, "macro_14": {"f1": 0.1}, "micro_5": {"f1": 0.1}},
            "radgraph": {"radgraph_f1": 0.2}, "hallucination_rate": 0.5, "ece": 0.1}


def _loc(pg, smr, chance=0.1):
    return {"n": 10, "pointing_game": pg, "smr": smr, "chance_area_fraction": chance}


def test_pipeline_rows_credit_head_and_report_prior():
    loc = {"all_positive_pairs": {"overall": _loc(0.55, 0.28)}, "center_prior_pairs": {"overall": _loc(0.55, 0.19)}}
    df = pipeline_rows([("no head", _m(), None, None), ("head", _m(), loc, {"aurc": 0.4, "flag_rate": 0.2})], W)
    assert df.loc[0, "explainability"] == 0.0
    assert math.isnan(df.loc[0, "explainability_center_prior"])
    e_head = 0.5 * ((0.55 - 0.1) / 0.9 + (0.28 - 0.1) / 0.9)
    e_prior = 0.5 * ((0.55 - 0.1) / 0.9 + (0.19 - 0.1) / 0.9)
    assert math.isclose(df.loc[1, "explainability"], e_head)
    assert math.isclose(df.loc[1, "explainability_center_prior"], e_prior)
    assert math.isclose(df.loc[1, "mts_primary"] - df.loc[1, "mts_primary_center_prior"], 0.3 * (e_head - e_prior))
    assert df.loc[1, "aurc"] == 0.4
