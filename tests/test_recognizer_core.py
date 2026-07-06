import numpy as np

from common.matching import Reference
from recognizer.core import Recognizer


class _FakeEmbedder:
    def __init__(self, emb):
        self._emb = emb

    def embed(self, frame):
        return self._emb


def test_embed_and_predict_returns_pred_and_embedding():
    emb = np.zeros(4, dtype=np.float32)
    emb[0] = 1.0
    rec = Recognizer(_FakeEmbedder(emb), Reference(emb[None, :]), threshold=0.35)
    pred, out = rec.embed_and_predict(np.zeros((8, 8, 3), np.uint8))
    assert pred.has_face and pred.is_me
    assert out is emb


def test_embed_and_predict_none_when_no_face():
    rec = Recognizer(_FakeEmbedder(None),
                     Reference(np.eye(4, dtype=np.float32)), threshold=0.35)
    pred, out = rec.embed_and_predict(np.zeros((8, 8, 3), np.uint8))
    assert not pred.has_face and out is None
