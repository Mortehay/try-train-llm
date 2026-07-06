import numpy as np

from common.adaptive import fit_adaptive
from common.matching import Prediction, Reference
from recognizer.learning import (
    PendingSample, SampleCollector, load_learned, save_learned,
)


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def _me(distance):
    return Prediction(is_me=True, distance=distance, confidence=round(1 - distance, 4),
                      has_face=True)


def _not_me(distance):
    return Prediction(is_me=False, distance=distance, confidence=round(1 - distance, 4),
                      has_face=True)


def _collector():
    ref = Reference(np.stack([_unit([1, 0, 0])]))
    return SampleCollector(ref, gallery_threshold=0.25, novelty_threshold=0.10,
                           negative_threshold=0.6)


def test_captures_strict_confident_novel_positive():
    c = _collector()
    captured = c.consider(_me(0.05), _unit([1, 0.5, 0]), "thumbA")
    assert captured is True
    assert len(c.pending()) == 1
    assert c.pending()[0].thumb == "thumbA"


def test_ignores_positive_above_learn_threshold():
    c = _collector()
    # within recognition (<=0.35) but above the strict learn threshold (0.25)
    assert c.consider(_me(0.30), _unit([1, 0.5, 0]), "t") is False
    assert c.pending() == []


def test_ignores_non_novel_duplicate():
    c = _collector()
    assert c.consider(_me(0.05), _unit([1, 0, 0]), "dup") is False  # == existing ref
    assert c.pending() == []


def test_confident_not_me_feeds_negatives_only():
    c = _collector()
    assert c.consider(_not_me(0.9), _unit([0, 1, 0]), "n") is False
    snap = c.snapshot()
    assert snap["negatives"] == 1 and snap["pending"] == []


def test_no_face_ignored():
    c = _collector()
    assert c.consider(Prediction(False, 1.0, 0.0, False), None, "x") is False


def test_pending_cap_drops_oldest():
    ref = Reference(np.stack([_unit([1, 0, 0])]))
    c = SampleCollector(ref, gallery_threshold=0.25, novelty_threshold=0.0,
                        pending_cap=2)
    for i in range(3):
        c.consider(_me(0.05), _unit([1, 0.1 * (i + 1), 0]), f"t{i}")
    ids = [p.id for p in c.pending()]
    assert len(ids) == 2 and "s1" not in ids  # oldest dropped


def test_discard_removes_specific_and_all():
    c = _collector()
    c.consider(_me(0.05), _unit([1, 0.5, 0]), "a")
    c.consider(_me(0.05), _unit([1, 0, 0.5]), "b")
    first = c.pending()[0].id
    c.discard([first])
    assert first not in [p.id for p in c.pending()]
    c.discard_all()
    assert c.pending() == []


def test_commit_extends_gallery_refits_and_clears_accepted():
    c = _collector()
    c.consider(_me(0.05), _unit([1, 0.5, 0]), "a")
    c.consider(_not_me(0.9), _unit([0, 1, 0]), "n")
    accept = [c.pending()[0].id]
    c.commit(accept)
    assert c.reference.embeddings.shape[0] == 2  # base + 1 learned
    snap = c.snapshot()
    assert snap["learned"]["committed"] == 1
    assert snap["learned"]["gallery_size"] == 2
    assert c.pending() == []


def test_save_and_load_round_trip(tmp_path):
    embs = np.stack([_unit([1, 0.5, 0]), _unit([1, 0, 0.5])])
    model = fit_adaptive(embs, np.stack([_unit([0, 1, 0])]))
    path = str(tmp_path / "me-v1.learned.npz")
    save_learned(path, embs, model)
    loaded_embs, loaded_model = load_learned(path)
    assert loaded_embs.shape == (2, 3)
    assert loaded_model is not None
    assert round(loaded_model.threshold, 4) == round(model.threshold, 4)


def test_load_missing_returns_empty(tmp_path):
    embs, model = load_learned(str(tmp_path / "nope.npz"))
    assert embs.size == 0 and model is None


def test_load_corrupt_returns_empty(tmp_path):
    p = tmp_path / "broken.npz"
    p.write_bytes(b"not a real npz file")
    embs, model = load_learned(str(p))
    assert embs.size == 0 and model is None


def test_empty_commit_does_not_persist(tmp_path):
    import os
    ref = Reference(np.stack([_unit([1, 0, 0])]))
    path = str(tmp_path / "me-v1.learned.npz")
    c = SampleCollector(ref, gallery_threshold=0.25, novelty_threshold=0.10,
                        negative_threshold=0.6, learned_path=path)
    c.commit([])  # nothing accepted
    assert not os.path.exists(path)
    assert c.snapshot()["learned"]["has_learned_file"] is False
