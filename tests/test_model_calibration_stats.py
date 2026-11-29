import numpy as np
import pandas as pd

from src.evaluation.chexbert_scorer import CHEXBERT_LABELS as LABELS
from src.evaluation.model_calibration_stats import sample_agreement


def test_sample_agreement_counts_matching_samples():
    uids = [1, 2]
    rows = []
    for j in range(4):
        for u in uids:
            lab = {c: 0 for c in LABELS}
            lab[LABELS[0]] = 1 if (u == 1 and j < 3) else 0
            rows.append({"uid": u, "sample": j, **lab})
    greedy = np.zeros((2, len(LABELS)), dtype=np.int8)
    greedy[0, 0] = 1
    a = sample_agreement(pd.DataFrame(rows), greedy, uids)
    assert a.shape == (2, len(LABELS))
    assert a[0, 0] == 0.75
    assert a[1, 0] == 1.0
    assert np.all(a[:, 1:] == 1.0)
