import numpy as np
import pytest

from common.matching import Reference, cosine_distance, predict


def test_cosine_distance_identical_is_zero(me_vec):
    assert cosine_distance(me_vec, me_vec) == 0.0


def test_cosine_distance_orthogonal_is_one(me_vec, other_vec):
    assert abs(cosine_distance(me_vec, other_vec) - 1.0) < 1e-6


def test_cosine_distance_normalizes_unnormalized_inputs(me_vec):
    assert cosine_distance(me_vec * 5.0, me_vec * 0.2) < 1e-6


def test_predict_me(reference, me_vec):
    pred = predict(me_vec, reference, threshold=0.35)
    assert pred.is_me and pred.has_face
    assert pred.distance == 0.0
    assert pred.confidence == 1.0


def test_predict_not_me(reference, other_vec):
    pred = predict(other_vec, reference, threshold=0.35)
    assert not pred.is_me and pred.has_face
    assert pred.distance > 0.35


def test_predict_no_face(reference):
    pred = predict(None, reference, threshold=0.35)
    assert not pred.is_me and not pred.has_face
    assert pred.confidence == 0.0


def test_reference_min_distance_uses_closest(me_vec, other_vec):
    ref = Reference(np.stack([other_vec, me_vec]))
    # A probe equal to me_vec should match on the closest (me) reference.
    assert ref.min_distance(me_vec) == 0.0


def test_reference_rejects_1d():
    import pytest

    with pytest.raises(ValueError):
        Reference(np.zeros(8, dtype=np.float32))


def test_reference_extend_appends_rows():
    ref = Reference(np.zeros((2, 4), dtype=np.float32))
    ref.extend(np.ones((3, 4), dtype=np.float32))
    assert ref.embeddings.shape == (5, 4)


def test_reference_extend_rejects_wrong_dim():
    ref = Reference(np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        ref.extend(np.ones((1, 5), dtype=np.float32))
