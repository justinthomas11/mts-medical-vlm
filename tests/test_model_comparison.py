import math

from src.evaluation.build_model_comparison import comparison_rows

W = {"primary": {"diagnostic": 0.4, "reliability": 0.3, "explainability": 0.3}}


def _m(micro, rg, ece, hall):
    return {"n_reports": 10, "lexical": {"bleu_1": 0.1, "bleu_4": 0.01, "rouge_l": 0.2},
            "clinical": {"micro_14": {"f1": micro}, "macro_14": {"f1": 0.1}, "micro_5": {"f1": 0.1}},
            "radgraph": {"radgraph_f1": rg}, "hallucination_rate": hall, "ece": ece}


def test_comparison_rows_never_credit_explainability():
    df = comparison_rows([("A", _m(0.4, 0.2, 0.1, 0.5), None),
                          ("B", _m(0.3, 0.3, 0.2, 0.6), {"aurc": 0.6, "flag_rate": 0.15})], W)
    assert list(df["explainability"]) == [0.0, 0.0]
    assert math.isclose(df.loc[0, "mts_primary"], 0.4 * 0.3 + 0.3 * 0.7)
    assert df.loc[1, "aurc_flag_v2"] == 0.6 and math.isnan(df.loc[0, "aurc_flag_v2"])
