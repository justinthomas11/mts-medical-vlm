import numpy as np

from src.evaluation.compare_models import compare_systems


def test_compare_systems_pairs_target_against_every_other_system():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (40, 14)).astype(np.int8)
    pred = {"M": y.copy(), "A": np.zeros_like(y), "B": 1 - y}
    rg = {"M": np.ones(40), "A": np.zeros(40)}
    out = compare_systems(y, pred, rg, "M", n_boot=200, seed=1)
    assert set(out) == {"M_minus_A", "M_minus_B"}
    assert out["M_minus_A"]["chexbert_micro_f1"]["delta"] > 0.9
    assert out["M_minus_A"]["radgraph_f1"]["delta"] == 1.0
    assert "radgraph_f1" not in out["M_minus_B"]          # B has no RadGraph scores
    assert out["M_minus_B"]["chexbert_macro_f1"]["delta"] > 0.9
