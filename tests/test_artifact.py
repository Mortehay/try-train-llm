import json

import numpy as np

from common.artifact import load_artifact, save_artifact, update_threshold


def _embeddings(n=5, dim=8):
    rng = np.eye(dim, dtype=np.float32)
    return np.stack([rng[i % dim] for i in range(n)])


def test_save_and_load_roundtrip(tmp_path):
    emb = _embeddings(5)
    hold = _embeddings(2)
    save_artifact(tmp_path, "me-v1", emb, hold, model_name="buffalo_l",
                  threshold=0.35, created_at="2026-06-09T00:00:00+00:00")

    art = load_artifact(tmp_path, "me-v1")
    assert art.version == "me-v1"
    assert art.reference.embeddings.shape == (5, 8)
    assert art.holdout.shape == (2, 8)
    assert art.threshold == 0.35
    assert art.manifest["n_enrolled"] == 5
    assert art.manifest["n_holdout"] == 2
    assert art.manifest["embedding_dim"] == 8
    assert art.manifest["model"] == "buffalo_l"


def test_save_writes_manifest_file(tmp_path):
    save_artifact(tmp_path, "me-v1", _embeddings(3), None,
                  model_name="buffalo_l", threshold=0.4)
    manifest = json.loads((tmp_path / "me-v1.manifest.json").read_text())
    assert manifest["n_holdout"] == 0
    assert manifest["metric"] == "cosine"


def test_extra_fields_merged(tmp_path):
    save_artifact(tmp_path, "me-v1", _embeddings(3), None,
                  model_name="m", threshold=0.4, extra={"enroll_source": "dir"})
    art = load_artifact(tmp_path, "me-v1")
    assert art.manifest["enroll_source"] == "dir"


def test_update_threshold(tmp_path):
    save_artifact(tmp_path, "me-v1", _embeddings(3), None,
                  model_name="m", threshold=0.4)
    update_threshold(tmp_path, "me-v1", 0.28)
    art = load_artifact(tmp_path, "me-v1")
    assert art.threshold == 0.28
    assert "threshold_calibrated_at" in art.manifest
