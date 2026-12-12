import numpy as np

from src.uncertainty.conformal_alignment import benjamini_hochberg, conformal_pvalues, select


def test_pvalues_count_misaligned_at_or_below():
    u_cal = np.array([0.1, 0.2, 0.3, 0.4])
    aligned = np.array([True, False, True, False])
    np.testing.assert_allclose(conformal_pvalues(u_cal, aligned, np.array([0.05, 0.2, 0.5])), [0.2, 0.4, 0.6])


def test_bh_step_up():
    p = np.array([0.01, 0.04, 0.03, 0.5])
    assert benjamini_hochberg(p, 0.2).tolist() == [True, True, True, False]
    assert not benjamini_hochberg(np.array([0.9, 0.95]), 0.1).any()


def test_fdr_controlled_in_simulation():
    rng = np.random.default_rng(0)
    fdp = []
    for _ in range(300):
        u = rng.uniform(size=400)
        aligned = rng.uniform(size=400) > u          # lower score -> more likely aligned
        keep = select(u[:200], aligned[:200], u[200:], 0.2)
        fdp.append((~aligned[200:][keep]).mean() if keep.any() else 0.0)
    assert np.mean(fdp) <= 0.2 + 0.02
