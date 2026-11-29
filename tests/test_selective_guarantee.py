import math

import numpy as np

from src.uncertainty.selective_guarantee import apply, certify, hoeffding_ucb


def test_hoeffding_ucb_adds_the_bound():
    loss = np.array([0.0, 1.0, 0.5, 0.5])
    assert math.isclose(hoeffding_ucb(loss, 0.1), 0.5 + math.sqrt(math.log(10) / 8))


def test_certify_keeps_low_scores_and_bounds_full_coverage():
    u = np.arange(100, dtype=float)
    loss = (u >= 50).astype(float)          # the most uncertain half is always wrong
    certs = certify(u, loss, coverages=(0.5, 1.0), delta=0.1)
    assert math.isclose(certs[0]["cal_coverage"], 0.5)
    assert certs[0]["cal_selective_risk"] == 0.0
    assert math.isclose(certs[1]["cal_selective_risk"], 0.5)
    assert certs[0]["certified_risk"] < certs[1]["certified_risk"]
    rows = apply(certs, u, loss)
    assert rows[0]["test_selective_risk"] == 0.0 and rows[0]["within_certificate"]
