import numpy as np

from src.evaluation.external_pooled import analyse


def test_analyse_levels_and_paired_deltas():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (40, 14)).astype(np.int8)
    pred = {"S0": y.copy(), "S1": np.zeros_like(y)}
    rg = {"S0": np.ones(40), "S1": np.zeros(40)}
    out = analyse(y, pred, rg, "S0", n_boot=50)
    assert out["n"] == 40
    assert out["levels"]["S0"]["micro_f1"] == 1.0 and out["levels"]["S0"]["hallucination"] == 0.0
    assert out["levels"]["S1"]["micro_f1"] == 0.0 and out["levels"]["S1"]["hallucination"] is None
    d = out["deltas"]["S0_minus_S1"]
    assert d["chexbert_micro_f1"]["delta"] == 1.0 and d["radgraph_f1"]["delta"] == 1.0
    assert d["chexbert_macro_f1"]["ci95"][0] > 0
