import numpy as np

from common.adaptive import AdaptiveModel, fit_adaptive


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def test_separable_classes_metric_perfect():
    # positives cluster near [1,0,0]; negatives near [0,1,0] -> perfectly separable
    pos = np.stack([_unit([1, 0.02 * i, 0]) for i in range(5)])
    neg = np.stack([_unit([0, 1, 0.02 * i]) for i in range(5)])
    m = fit_adaptive(pos, neg)
    assert m.n_pos == 5 and m.n_neg == 5
    assert m.metric == 1.0
    # threshold sits between the (small) positive spread and the (large) negative distance
    assert 0.0 < m.threshold < 1.0


def test_no_negatives_metric_zero():
    pos = np.stack([_unit([1, 0, 0]), _unit([1, 0.05, 0])])
    neg = np.zeros((0, 3), dtype=np.float32)
    m = fit_adaptive(pos, neg)
    assert m.n_pos == 2 and m.n_neg == 0
    assert m.metric == 0.0


def test_no_positives_degenerate():
    pos = np.zeros((0, 3), dtype=np.float32)
    neg = np.stack([_unit([0, 1, 0])])
    m = fit_adaptive(pos, neg)
    assert m.n_pos == 0 and m.metric == 0.0
    assert isinstance(m, AdaptiveModel)
