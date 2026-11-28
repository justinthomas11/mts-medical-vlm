import pandas as pd
import pytest

from src.evaluation.localization_stats import paired_table


def _df(hits, prior):
    return pd.DataFrame({"uid": [1, 1, 2], "condition": ["A", "B", "A"], "hit": hits, "prior_hit": prior})


def test_paired_table_aligns_pairs():
    w = paired_table(_df([0, 1, 0], [1, 1, 0]), _df([1, 1, 1], [1, 1, 0]))
    assert list(w.columns) == ["image", "condition", "clip", "prior", "raddino"]
    assert w["raddino"].sum() == 3 and w["clip"].sum() == 1


def test_paired_table_rejects_mismatched_pairs():
    other = _df([1, 1, 1], [1, 1, 0]).assign(uid=[1, 1, 3])
    with pytest.raises(ValueError):
        paired_table(_df([0, 1, 0], [1, 1, 0]), other)
