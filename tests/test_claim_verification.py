import numpy as np
import pandas as pd

from src.uncertainty.claim_verification import (FINDINGS, build_claims, conformal_tau, edited_labels, evaluate,
                                                max_false_score)

LABELS = FINDINGS + ["No Finding"]


def _frame(uids, pos):
    d = pd.DataFrame(0, index=range(len(uids)), columns=LABELS)
    d.insert(0, "uid", uids)
    for i, fs in enumerate(pos):
        for f in fs:
            d.loc[i, f] = 1
    return d


def _setup():
    gen = _frame([1, 2], [["Cardiomegaly", "Edema"], ["Edema"]])
    ref = _frame([1, 2], [["Cardiomegaly"], []])
    smp = pd.concat([_frame([1, 2], [["Cardiomegaly"], ["Edema"]]).assign(sample=k) for k in range(5)])
    ev = pd.DataFrame({"uid": [1, 2], **{f"img_{f}": [0.5, 0.5] for f in FINDINGS},
                       **{f"retr_{f}": [0.0, 0.0] for f in FINDINGS}})
    ev.loc[0, "img_Cardiomegaly"] = 0.9
    return gen, ref, smp, ev


def test_claims_and_scores():
    gen, ref, smp, ev = _setup()
    c = build_claims(gen, smp, ref, ev)
    assert len(c) == 3 and c["correct"].tolist() == [1, 0, 0]
    assert c["agree"].tolist() == [1.0, 0.0, 1.0]
    assert np.isclose(c.loc[0, "fused"], (1.0 + 0.9 + 0.0) / 3)
    np.testing.assert_allclose(max_false_score(c, "agree"), [0.0, 1.0])


def test_conformal_tau_rank_and_inf():
    r = np.array([0.1, 0.2, 0.3, 0.4])
    assert conformal_tau(r, 0.5) == 0.3          # ceil(5 * 0.5) = 3rd smallest
    assert conformal_tau(r, 0.1) == np.inf       # rank 5 > n: keep nothing


def test_evaluate_and_edit():
    gen, ref, smp, ev = _setup()
    c = build_claims(gen, smp, ref, ev)
    m = evaluate(c, "image", 0.5)                # keeps only the correct cardiomegaly claim
    assert m["violation_rate"] == 0.0 and m["precision_kept"] == 1.0 and m["correct_kept"] == 1.0
    e = edited_labels(gen, c, "image", 0.5, LABELS).set_index("uid")
    assert e.at[1, "Edema"] == 0 and e.at[1, "Cardiomegaly"] == 1 and e.at[1, "No Finding"] == 0
    assert e.at[2, "Edema"] == 0 and e.at[2, "No Finding"] == 1
