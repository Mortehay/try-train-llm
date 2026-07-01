import numpy as np

from common.matching import Reference
from eval.core import (frr_at, frr_table, holdout_min_distances,
                       recommend_threshold)


def _ref_and_holdout():
    # 2-D embeddings; reference is a single unit vector along x.
    ref = Reference(np.array([[1.0, 0.0]], dtype=np.float32))
    # Three holdout vectors at increasing angle -> increasing cosine distance.
    holdout = np.array([
        [1.0, 0.0],    # distance 0.0
        [0.9, 0.1],    # small distance
        [0.6, 0.4],    # larger distance
    ], dtype=np.float32)
    return ref, holdout


def test_holdout_min_distances_monotonic():
    ref, holdout = _ref_and_holdout()
    d = holdout_min_distances(ref, holdout)
    assert d.shape == (3,)
    assert d[0] < d[1] < d[2]
    assert abs(d[0]) < 1e-6


def test_frr_at_rejects_beyond_threshold():
    d = np.array([0.0, 0.1, 0.4], dtype=np.float32)
    assert frr_at(d, threshold=0.5) == 0.0        # all accepted
    assert frr_at(d, threshold=0.2) == 1 / 3       # only 0.4 rejected
    assert frr_at(d, threshold=0.05) == 2 / 3      # 0.1 and 0.4 rejected


def test_frr_at_empty_is_zero():
    assert frr_at(np.zeros((0,)), 0.3) == 0.0


def test_frr_table_shape():
    table = frr_table(np.array([0.1, 0.2]), [0.15, 0.25])
    assert table == [(0.15, 0.5), (0.25, 0.0)]


def test_recommend_accepts_all_by_default():
    d = np.array([0.0, 0.1, 0.3], dtype=np.float32)
    rec = recommend_threshold(d, margin=0.02, max_cap=0.55)
    assert rec.threshold >= 0.3
    assert rec.frr_at_threshold == 0.0
    assert not rec.capped


def test_recommend_caps_when_spread_too_wide():
    d = np.array([0.0, 0.7], dtype=np.float32)  # max 0.7 > cap
    rec = recommend_threshold(d, margin=0.02, max_cap=0.55)
    assert rec.threshold == 0.55
    assert rec.capped
    assert rec.frr_at_threshold > 0.0  # the 0.7 probe is still rejected


def test_recommend_empty_holdout():
    rec = recommend_threshold(np.zeros((0,)), min_floor=0.2)
    assert rec.threshold == 0.2
