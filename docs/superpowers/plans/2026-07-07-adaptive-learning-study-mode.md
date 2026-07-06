# Adaptive Learning ("Study Mode") Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an optional online-learning subsystem that, while watching the stream, auto-captures high-confidence candidate samples of the user, lets the user review (thumbnails, per-item reject) and commit them, then augments the reference gallery (Tier A) and refits a small display-only adaptive classifier (Tier B), persisting committed learning to a separate reversible `learned.npz` and surfacing it in a Learning tab + header pill.

**Architecture:** Learning lives at the data/matching layer — no CNN training. A pure `fit_adaptive` (Tier B) plus a `SampleCollector` (gating, buffers, commit, persistence) run inside the recognizer; committed positive embeddings extend the existing `Reference` (Tier A, which the matcher already uses via min-distance). State flows over the existing telemetry → `/ingest` → `/ws` rails as a new `learning` type; commit/reject travel browser → web `/learn/*` proxy → recognizer.

**Tech Stack:** Python 3 / FastAPI / numpy / onnxruntime (inference only) backend; React 19 + TypeScript + Vite + Tailwind v4 + Vitest/RTL frontend. Tests: `make test` (pytest), `make web-test` (vitest).

## Global Constraints

- **CPU-only, no torch, no CNN training** — learning is gallery augmentation + a small classifier fit on collected embeddings only.
- **Tier B is display-only (v1):** the `is_me` decision rule in `common/matching.py::predict` MUST NOT change. The fitted adaptive threshold is reported, never used to decide recognition.
- **Base enrolled artifact untouched:** committed learning writes ONLY to a separate `<version>.learned.npz`; deleting it fully reverts. Never write to `<version>.npz`.
- **Learning requires recognition on** — the captured embedding comes from the recognition pass; the `learn` switch is inert when `recognize_enabled` is off.
- **Bounded buffers:** pending positives cap 50 (drop-oldest), negatives ring cap 200.
- **Best-effort telemetry:** learning pushes go through the existing bounded 256-slot queue; a collector exception in the loop must never kill capture (swallow like the detection block).
- **Existing recognition/detection/describe behavior unchanged.**
- **Git:** stage specific files only (never `git add -A` / `git commit -am`). End every commit message with:
  `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>`
- **Determinism in tests:** candidate ids come from a monotonic counter (`s1`, `s2`, …), not uuid/time.

## File Structure

**Create (backend):**
- `src/common/adaptive.py` — `AdaptiveModel` dataclass + pure `fit_adaptive(positives, negatives)`.
- `src/recognizer/learning.py` — `PendingSample`, `SampleCollector`, `save_learned`/`load_learned`.
- `tests/test_adaptive.py`, `tests/test_learning.py`.

**Modify (backend):**
- `src/common/matching.py` — add `Reference.extend`.
- `src/recognizer/core.py` — add `Recognizer.embed_and_predict`; `process_frame` delegates.
- `src/common/telemetry.py` — add `learning_envelope` + `push_learning`.
- `src/recognizer/capture_loop.py` — add `learn_enabled` + `collector`; wire into `_consume`.
- `src/common/config.py` — add learn autostart + threshold settings.
- `src/recognizer/app.py` — build/load collector, wire loop, `/control` learn, `/learn/*` endpoints, status.
- `src/web/collector.py` — store latest `learning`; include in snapshot.
- `src/web/app.py` — `_ALLOWED` add `learning`; `/learn/commit` + `/learn/discard` proxies.
- `src/web/health.py` — `forward_post` helper; `_recognizer` includes `learn`.

**Create (frontend):**
- `src/web/frontend/src/components/StudyingPill.tsx`
- `src/web/frontend/src/components/LearningView.tsx`
- `src/web/frontend/src/components/__tests__/StudyingPill.test.tsx`, `LearningView.test.tsx`

**Modify (frontend):**
- `src/web/frontend/src/types.ts` — `PendingSample`, `LearnedStats`, `LearningItem`, unions.
- `src/web/frontend/src/hooks/useTelemetrySocket.ts` — `learning` state.
- `src/web/frontend/src/components/ControlToggles.tsx` — `learn` switch.
- `src/web/frontend/src/components/Header.tsx` — `learning` view/tab.
- `src/web/frontend/src/health.ts` — `learn?` field.
- `src/web/frontend/src/App.tsx` — learning view, pill, commit/discard handlers.

---

### Task 1: Adaptive classifier fit (`adaptive.py`)

Pure Tier-B model: fit a positive centroid + a separating threshold + a quality metric from collected embeddings. No I/O, no framework.

**Files:**
- Create: `src/common/adaptive.py`
- Test: `tests/test_adaptive.py`

**Interfaces:**
- Consumes: `common.matching.cosine_distance`.
- Produces: `AdaptiveModel(centroid: np.ndarray, threshold: float, metric: float, n_pos: int, n_neg: int)`; `fit_adaptive(positives: np.ndarray, negatives: np.ndarray) -> AdaptiveModel`. Inputs are 2-D arrays `(n, dim)` (either may be `(0, dim)`).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_adaptive.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_adaptive.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'common.adaptive'`

- [ ] **Step 3: Implement `adaptive.py`**

```python
# src/common/adaptive.py
"""Tier-B adaptive classifier (display-only).

Fits a positive centroid + a separating cosine-distance threshold from collected
embeddings, and reports a quality metric (fraction of collected samples correctly
classified). Pure and deterministic; never used to decide recognition in v1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.matching import cosine_distance


@dataclass
class AdaptiveModel:
    centroid: np.ndarray  # (dim,) unit vector, or empty when no positives
    threshold: float
    metric: float
    n_pos: int
    n_neg: int


def fit_adaptive(positives: np.ndarray, negatives: np.ndarray) -> AdaptiveModel:
    P = np.asarray(positives, dtype=np.float32)
    N = np.asarray(negatives, dtype=np.float32)
    n_pos = int(P.shape[0]) if P.ndim == 2 else 0
    n_neg = int(N.shape[0]) if N.ndim == 2 else 0
    if n_pos == 0:
        return AdaptiveModel(np.zeros(0, np.float32), 0.0, 0.0, 0, n_neg)
    centroid = P.mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
    pos_d = np.array([cosine_distance(p, centroid) for p in P], dtype=np.float32)
    if n_neg == 0:
        return AdaptiveModel(centroid, float(pos_d.mean()), 0.0, n_pos, 0)
    neg_d = np.array([cosine_distance(n, centroid) for n in N], dtype=np.float32)
    threshold = float(np.clip((pos_d.mean() + neg_d.mean()) / 2.0, 0.0, 2.0))
    correct = int((pos_d <= threshold).sum() + (neg_d > threshold).sum())
    metric = round(correct / float(n_pos + n_neg), 4)
    return AdaptiveModel(centroid, threshold, metric, n_pos, n_neg)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_adaptive.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/common/adaptive.py tests/test_adaptive.py
git commit -m "$(printf 'feat(learning): pure adaptive classifier fit (Tier B)\n\nCo-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>')"
```

---

### Task 2: Recognizer engine hooks (`Reference.extend` + `embed_and_predict`)

Two small engine-layer changes the learning subsystem consumes: grow the reference gallery (Tier A) and expose the embedding the recognition pass already computes (no second inference).

**Files:**
- Modify: `src/common/matching.py` (add `Reference.extend`)
- Modify: `src/recognizer/core.py` (add `embed_and_predict`, delegate `process_frame`)
- Test: `tests/test_matching.py` (add), `tests/test_recognizer_core.py` (add)

**Interfaces:**
- Produces: `Reference.extend(embeddings: np.ndarray) -> None` (appends `(k, dim)` rows; raises `ValueError` on dim mismatch); `Recognizer.embed_and_predict(frame) -> tuple[Prediction, Optional[np.ndarray]]`. `process_frame(frame) -> Prediction` unchanged for callers.
- Consumes: existing `Reference`, `predict`, `Prediction`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_matching.py  (append these; keep existing tests)
import numpy as np
import pytest

from common.matching import Reference


def test_reference_extend_appends_rows():
    ref = Reference(np.zeros((2, 4), dtype=np.float32))
    ref.extend(np.ones((3, 4), dtype=np.float32))
    assert ref.embeddings.shape == (5, 4)


def test_reference_extend_rejects_wrong_dim():
    ref = Reference(np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        ref.extend(np.ones((1, 5), dtype=np.float32))
```

```python
# tests/test_recognizer_core.py  (append; keep existing tests)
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_matching.py -k extend tests/test_recognizer_core.py -k embed_and_predict -v`
Expected: FAIL (`AttributeError: 'Reference' object has no attribute 'extend'` / `'Recognizer' object has no attribute 'embed_and_predict'`)

- [ ] **Step 3: Implement**

In `src/common/matching.py`, add to `class Reference` (after `min_distance`):

```python
    def extend(self, embeddings: np.ndarray) -> None:
        """Append reference embeddings in place (Tier-A gallery augmentation)."""
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[1] != self.embeddings.shape[1]:
            raise ValueError("embeddings must be 2-D matching the reference dim")
        self.embeddings = np.vstack([self.embeddings, embeddings])
```

In `src/recognizer/core.py`, replace `process_frame` with:

```python
    def embed_and_predict(self, frame: np.ndarray):
        """Return (Prediction, embedding). The embedding is None when no face."""
        emb = self.embedder.embed(frame)
        pred = predict(emb, self.reference, self.threshold)
        with self._lock:
            self._latest = pred
            self.frames_processed += 1
            if not pred.has_face:
                self.no_face_frames += 1
            elif pred.is_me:
                self.me_detections += 1
        return pred, emb

    def process_frame(self, frame: np.ndarray) -> Prediction:
        pred, _ = self.embed_and_predict(frame)
        return pred
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_matching.py tests/test_recognizer_core.py -v`
Expected: PASS (existing + new tests)

- [ ] **Step 5: Commit**

```bash
git add src/common/matching.py src/recognizer/core.py tests/test_matching.py tests/test_recognizer_core.py
git commit -m "$(printf 'feat(learning): Reference.extend + Recognizer.embed_and_predict hooks\n\nCo-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>')"
```

---

### Task 3: Sample collector + learned-file persistence (`learning.py`)

The heart of the feature: gate candidates, hold pending/negatives buffers, commit (extend gallery + refit + persist), and snapshot for telemetry. Persistence writes ONLY the learned additions to a separate file.

**Files:**
- Create: `src/recognizer/learning.py`
- Test: `tests/test_learning.py`

**Interfaces:**
- Consumes: `common.adaptive.fit_adaptive` / `AdaptiveModel`; `common.matching.Reference` / `cosine_distance`.
- Produces:
  - `PendingSample(id: str, emb: np.ndarray, thumb: str, confidence: float, novelty: float)`
  - `SampleCollector(reference, *, gallery_threshold=0.25, novelty_threshold=0.10, negative_threshold=0.6, pending_cap=50, negatives_cap=200, learned_path=None, learned_embeddings=None, model=None)`
    - `consider(pred, emb, thumb) -> bool` (True when a positive candidate captured)
    - `pending() -> list[PendingSample]`, `discard(ids: list[str])`, `discard_all()`, `commit(accept_ids: list[str]) -> None`
    - `snapshot(studying: bool = False, learn_enabled: bool = True) -> dict`
  - `save_learned(path, embeddings, model)`, `load_learned(path) -> tuple[np.ndarray, Optional[AdaptiveModel]]`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_learning.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_learning.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'recognizer.learning'`)

- [ ] **Step 3: Implement `learning.py`**

```python
# src/recognizer/learning.py
"""Online-learning sample collector (auto-capture, manual-commit) + persistence.

Captures high-confidence, novel "me" embeddings from the stream into a pending
tray and confident "not-me" embeddings into a negatives ring. Commit extends the
reference gallery (Tier A), refits the adaptive classifier (Tier B, display-only),
and persists ONLY the learned additions to a separate file so deleting it reverts.
Thread-safe: a lock guards all mutable state (mirrors Recognizer).
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from common.adaptive import AdaptiveModel, fit_adaptive
from common.matching import Reference, cosine_distance


@dataclass
class PendingSample:
    id: str
    emb: np.ndarray
    thumb: str
    confidence: float
    novelty: float


class SampleCollector:
    def __init__(self, reference: Reference, *, gallery_threshold: float = 0.25,
                 novelty_threshold: float = 0.10, negative_threshold: float = 0.6,
                 pending_cap: int = 50, negatives_cap: int = 200,
                 learned_path: Optional[str] = None, learned_embeddings=None,
                 model: Optional[AdaptiveModel] = None):
        self.reference = reference
        self.gallery_threshold = gallery_threshold
        self.novelty_threshold = novelty_threshold
        self.negative_threshold = negative_threshold
        self.pending_cap = pending_cap
        self.learned_path = learned_path
        self._learned = [np.asarray(e, dtype=np.float32)
                         for e in (learned_embeddings or [])]
        self._model = model
        self._pending: "OrderedDict[str, PendingSample]" = OrderedDict()
        self._negatives = deque(maxlen=negatives_cap)
        self._counter = 0
        self._lock = threading.Lock()

    def _novelty(self, emb: np.ndarray) -> float:
        dists = [self.reference.min_distance(emb)]
        dists.extend(cosine_distance(emb, ps.emb) for ps in self._pending.values())
        return float(min(dists))

    def consider(self, pred, emb, thumb: str) -> bool:
        if emb is None or not pred.has_face:
            return False
        emb = np.asarray(emb, dtype=np.float32)
        with self._lock:
            if pred.is_me and pred.distance <= self.gallery_threshold:
                novelty = self._novelty(emb)
                if novelty >= self.novelty_threshold:
                    self._counter += 1
                    sid = f"s{self._counter}"
                    self._pending[sid] = PendingSample(
                        sid, emb, thumb, float(pred.confidence), round(novelty, 4))
                    while len(self._pending) > self.pending_cap:
                        self._pending.popitem(last=False)  # drop oldest
                    return True
                return False
            if (not pred.is_me) and pred.distance >= self.negative_threshold:
                self._negatives.append(emb)
            return False

    def pending(self) -> list:
        with self._lock:
            return list(self._pending.values())

    def discard(self, ids) -> None:
        with self._lock:
            for i in ids:
                self._pending.pop(i, None)

    def discard_all(self) -> None:
        with self._lock:
            self._pending.clear()

    def commit(self, accept_ids) -> None:
        with self._lock:
            accepted = [self._pending.pop(i) for i in accept_ids if i in self._pending]
            for ps in accepted:
                self._learned.append(ps.emb)
            if accepted:
                self.reference.extend(np.stack([ps.emb for ps in accepted]))
            self._refit_locked()
            self._persist_locked()

    def _refit_locked(self) -> None:
        positives = self.reference.embeddings
        negatives = (np.stack(list(self._negatives)) if self._negatives
                     else np.zeros((0, positives.shape[1]), np.float32))
        self._model = fit_adaptive(positives, negatives)

    def _persist_locked(self) -> None:
        if self.learned_path is None:
            return
        embs = (np.stack(self._learned) if self._learned
                else np.zeros((0, self.reference.dim), np.float32))
        save_learned(self.learned_path, embs, self._model)

    def snapshot(self, studying: bool = False, learn_enabled: bool = True) -> dict:
        with self._lock:
            pending = [{"id": ps.id, "thumb": ps.thumb, "confidence": ps.confidence,
                        "novelty": ps.novelty} for ps in self._pending.values()]
            metric = float(self._model.metric) if self._model is not None else 0.0
            learned = {
                "gallery_size": int(self.reference.embeddings.shape[0]),
                "committed": len(self._learned),
                "metric": metric,
                "has_learned_file": bool(self.learned_path
                                         and os.path.exists(self.learned_path)),
            }
            return {"learn_enabled": bool(learn_enabled), "studying": bool(studying),
                    "pending": pending, "negatives": len(self._negatives),
                    "learned": learned}


def save_learned(path: str, embeddings: np.ndarray, model: Optional[AdaptiveModel]) -> None:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    np.savez(
        path,
        embeddings=embeddings,
        centroid=(model.centroid if model is not None else np.zeros(0, np.float32)),
        threshold=np.float32(model.threshold if model is not None else 0.0),
        metric=np.float32(model.metric if model is not None else 0.0),
    )


def load_learned(path: str):
    """Return (embeddings, AdaptiveModel|None). Missing/corrupt -> (empty, None)."""
    if not path or not os.path.exists(path):
        return np.zeros((0, 0), np.float32), None
    try:
        with np.load(path) as d:
            embs = np.asarray(d["embeddings"], dtype=np.float32)
            model = AdaptiveModel(
                centroid=np.asarray(d["centroid"], np.float32),
                threshold=float(d["threshold"]), metric=float(d["metric"]),
                n_pos=int(embs.shape[0]), n_neg=0)
        return embs, model
    except Exception:
        return np.zeros((0, 0), np.float32), None
```

Note: `save_learned` writes the `.npz` at the exact `path` given (numpy appends `.npz` only when the path lacks that suffix; the app always passes a `…learned.npz` path, so no double suffix).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_learning.py -v`
Expected: PASS (11 passed)

- [ ] **Step 5: Commit**

```bash
git add src/recognizer/learning.py tests/test_learning.py
git commit -m "$(printf 'feat(learning): SampleCollector + learned.npz persistence\n\nCo-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>')"
```

---

### Task 4: Telemetry envelope + capture-loop wiring

Add the `learning` telemetry type and emit it from the capture loop when learning is enabled — reusing `embed_and_predict` so recognition isn't run twice.

**Files:**
- Modify: `src/common/telemetry.py` (add `learning_envelope`, `push_learning`)
- Modify: `src/recognizer/capture_loop.py` (add `learn_enabled`, `collector`; wire `_consume`)
- Test: `tests/test_telemetry.py` (add), `tests/test_capture_loop.py` (add)

**Interfaces:**
- Consumes: `SampleCollector` (Task 3), `Recognizer.embed_and_predict` (Task 2).
- Produces: `telemetry.learning_envelope(source, state, ts) -> dict`; `telemetry.push_learning(state: dict)`; `CaptureLoop(..., learn_enabled=False, collector=None)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_telemetry.py  (append; keep existing tests)
from common.telemetry import learning_envelope


def test_learning_envelope_shape():
    state = {"learn_enabled": True, "studying": True, "pending": [],
             "negatives": 3, "learned": {"gallery_size": 5, "committed": 2,
                                         "metric": 0.9, "has_learned_file": True}}
    env = learning_envelope("recognizer", state, 12.0)
    assert env["type"] == "learning" and env["ts"] == 12.0
    assert env["source"] == "recognizer"
    assert env["studying"] is True and env["negatives"] == 3
```

```python
# tests/test_capture_loop.py  (append; keep existing tests. If this file does not
# exist, create it with these imports.)
import numpy as np

from common.matching import Prediction, Reference
from recognizer.capture_loop import CaptureLoop


class _OneShotSource:
    """Yields a single frame then stops so _consume returns."""
    def __init__(self):
        self._frames = [np.zeros((8, 8, 3), np.uint8)]

    def __iter__(self):
        return iter(self._frames)

    def close(self):
        pass


class _FakeRecognizer:
    reference = Reference(np.eye(4, dtype=np.float32))
    description = None

    def embed_and_predict(self, frame):
        return Prediction(True, 0.05, 0.95, True), np.zeros(4, np.float32)

    def process_frame(self, frame):
        return Prediction(True, 0.05, 0.95, True)


class _FakeCollector:
    def __init__(self):
        self.considered = 0

    def consider(self, pred, emb, thumb):
        self.considered += 1
        return True

    def snapshot(self, studying=False, learn_enabled=True):
        return {"learn_enabled": learn_enabled, "studying": studying,
                "pending": [], "negatives": 0,
                "learned": {"gallery_size": 4, "committed": 0, "metric": 0.0,
                            "has_learned_file": False}}


def test_learn_enabled_pushes_learning(monkeypatch):
    pushed = []
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_learning",
                        lambda state: pushed.append(state))
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", lambda p: None)
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_frame",
                        lambda *a, **k: None)
    monkeypatch.setattr("recognizer.capture_loop.encode_thumbnail", lambda f: "thumb")
    col = _FakeCollector()
    loop = CaptureLoop(_FakeRecognizer(), _OneShotSource(), fps=0.0,
                       recognize_enabled=True, learn_enabled=True, collector=col)
    loop._consume()
    assert col.considered == 1 and len(pushed) == 1
    assert pushed[0]["studying"] is True


def test_learn_disabled_pushes_nothing(monkeypatch):
    pushed = []
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_learning",
                        lambda state: pushed.append(state))
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", lambda p: None)
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_frame",
                        lambda *a, **k: None)
    loop = CaptureLoop(_FakeRecognizer(), _OneShotSource(), fps=0.0,
                       recognize_enabled=True, learn_enabled=False,
                       collector=_FakeCollector())
    loop._consume()
    assert pushed == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_telemetry.py -k learning_envelope tests/test_capture_loop.py -k learn -v`
Expected: FAIL (`ImportError: cannot import name 'learning_envelope'` / `TypeError: __init__() got an unexpected keyword argument 'learn_enabled'`)

- [ ] **Step 3: Implement**

In `src/common/telemetry.py`, add after `detection_envelope` (near line 35):

```python
def learning_envelope(source: str, state: dict, ts: float) -> dict:
    return {"type": "learning", "ts": ts, "source": source, **state}
```

and add after `push_detection` (near line 144):

```python
def push_learning(state: dict) -> None:
    if _client is None:
        return
    _client.send(learning_envelope(_source, state, _clock()))
```

In `src/recognizer/capture_loop.py`, extend the constructor signature and store the fields:

```python
    def __init__(self, recognizer: Recognizer, source: FrameSource, fps: float = 2.0,
                 trigger=None, reconnect: bool = False,
                 backoff=(1.0, 2.0, 5.0, 10.0),
                 capture_enabled: bool = True, recognize_enabled: bool = True,
                 detector=None, detect_enabled: bool = False,
                 learn_enabled: bool = False, collector=None):
```

and after `self.detect_enabled = detect_enabled` (line 41):

```python
        self.learn_enabled = learn_enabled
        self.collector = collector
```

In `_consume`, replace the `if self.recognize_enabled:` block's first line
(`pred = self.recognizer.process_frame(frame)`) and add the learning push. The
block becomes:

```python
            if self.recognize_enabled:
                if self.learn_enabled and self.collector is not None:
                    pred, emb = self.recognizer.embed_and_predict(frame)
                else:
                    pred = self.recognizer.process_frame(frame)
                    emb = None
                telemetry.push_event(pred)
                if pred.has_face and pred.is_me:
                    _log.info("me ✓ conf=%.2f dist=%.2f", pred.confidence, pred.distance)
                elif pred.has_face:
                    _log.info("not-me dist=%.2f", pred.distance)
                else:
                    _log.info("no face")
                if self.learn_enabled and self.collector is not None and emb is not None:
                    try:
                        studying = self.collector.consider(pred, emb,
                                                           encode_thumbnail(frame))
                        telemetry.push_learning(self.collector.snapshot(
                            studying=studying, learn_enabled=self.learn_enabled))
                    except Exception:
                        pass  # learning must never break the loop
                if self.trigger is not None:
                    self.trigger.maybe_trigger(frame, pred)
                if pred.has_face and pred.is_me and self._gallery.due():
                    try:
                        telemetry.push_detection(encode_thumbnail(frame),
                                                 self.recognizer.description,
                                                 pred.confidence)
                    except Exception:
                        pass  # a bad frame must never break the loop
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_telemetry.py tests/test_capture_loop.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/common/telemetry.py src/recognizer/capture_loop.py tests/test_telemetry.py tests/test_capture_loop.py
git commit -m "$(printf 'feat(learning): learning telemetry envelope + capture-loop wiring\n\nCo-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>')"
```

---

### Task 5: Recognizer app — config, startup load, control + `/learn` endpoints

Wire the collector into the recognizer service: config settings, load `learned.npz` at startup (extend gallery), pass to the loop, expose the `learn` flag on `/control` + `/status`, and add commit/discard endpoints.

**Files:**
- Modify: `src/common/config.py`
- Modify: `src/recognizer/app.py`
- Test: `tests/test_recognizer_app.py` (add; if absent, create with the imports shown)

**Interfaces:**
- Consumes: `SampleCollector`, `load_learned` (Task 3); `CaptureLoop(learn_enabled=, collector=)` (Task 4).
- Produces: recognizer `POST /control` accepts `{"learn": bool}`; `/status` includes `"learn"`; `POST /learn/commit` (`{"accept": [ids]}`) and `POST /learn/discard` (`{"ids": [ids]}` or `{}` for all) return the collector snapshot.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_recognizer_app.py  (append; keep existing tests)
import numpy as np
from fastapi.testclient import TestClient

from common.config import Config
from common.matching import Reference
from recognizer.core import Recognizer


class _FakeEmbedder:
    def embed(self, frame):
        return None


def _app(tmp_path):
    from recognizer.app import create_app
    rec = Recognizer(_FakeEmbedder(), Reference(np.eye(4, dtype=np.float32)),
                     threshold=0.35)

    class _Src:
        def __iter__(self):
            return iter(())

        def close(self):
            pass

    cfg = Config()
    object.__setattr__(cfg, "models_dir", str(tmp_path))
    return create_app(recognizer=rec, frame_source=_Src(), config=cfg,
                      start_loop=False)


def test_control_toggles_learn(tmp_path):
    client = TestClient(_app(tmp_path))
    body = client.post("/control", json={"learn": True}).json()
    assert body["learn"] is True
    assert client.get("/status").json()["learn"] is True


def test_learn_discard_all_returns_snapshot(tmp_path):
    client = TestClient(_app(tmp_path))
    snap = client.post("/learn/discard", json={}).json()
    assert snap["pending"] == []
    assert "learned" in snap and "gallery_size" in snap["learned"]


def test_learn_commit_empty_ok(tmp_path):
    client = TestClient(_app(tmp_path))
    snap = client.post("/learn/commit", json={"accept": []}).json()
    assert snap["learned"]["committed"] == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_recognizer_app.py -k "learn" -v`
Expected: FAIL (`KeyError: 'learn'` on `/status`, or 404/405 on `/learn/*`)

- [ ] **Step 3: Implement**

In `src/common/config.py`, add inside `class Config` (after the `detect_autostart` line, ~line 53):

```python
    learn_autostart: bool = _bool("LEARN_AUTOSTART", False)
    learn_gallery_threshold: float = _float("LEARN_GALLERY_THRESHOLD", 0.25)
    learn_novelty_threshold: float = _float("LEARN_NOVELTY_THRESHOLD", 0.10)
    learn_negative_threshold: float = _float("LEARN_NEGATIVE_THRESHOLD", 0.6)
```

In `src/recognizer/app.py`, add imports near the top:

```python
from recognizer.learning import SampleCollector, load_learned
```

After the recognizer is constructed and before building the loop (after line 45,
inside `create_app`), build the collector — placed so it runs for BOTH the
default and the injected-recognizer paths:

```python
    learned_path = str(Path(config.models_dir) / f"{config.artifact_version}.learned.npz")
    learned_embs, learned_model = load_learned(learned_path)
    if learned_embs.size and learned_embs.shape[1] == recognizer.reference.dim:
        recognizer.reference.extend(learned_embs)
        pre_learned = [e for e in learned_embs]
    else:
        pre_learned = None
    collector = SampleCollector(
        recognizer.reference,
        gallery_threshold=config.learn_gallery_threshold,
        novelty_threshold=config.learn_novelty_threshold,
        negative_threshold=config.learn_negative_threshold,
        learned_path=learned_path,
        learned_embeddings=pre_learned,
        model=learned_model,
    )
    app.state.collector = collector
```

Note: this block must go AFTER `app = FastAPI(...)` and `app.state.recognizer = recognizer` (so `app.state` exists) but BEFORE the `CaptureLoop(...)` construction. Move the collector block accordingly (i.e., just above `source = frame_source or ...`).

Extend the loop construction to pass learning in:

```python
    loop = CaptureLoop(recognizer, source, fps=config.fps, trigger=trigger,
                       reconnect=True,
                       capture_enabled=config.capture_autostart,
                       recognize_enabled=config.recognize_autostart,
                       detector=detector,
                       detect_enabled=config.detect_autostart,
                       learn_enabled=config.learn_autostart,
                       collector=collector)
```

Update `_control_state` to include learn:

```python
    def _control_state() -> dict:
        lp = app.state.loop
        if lp is None:
            return {"capture": False, "recognize": False, "detect": False,
                    "learn": False}
        return {"capture": lp.capture_enabled, "recognize": lp.recognize_enabled,
                "detect": lp.detect_enabled, "learn": lp.learn_enabled}
```

Add the learn branch in `control`:

```python
            if "learn" in patch:
                lp.learn_enabled = bool(patch["learn"])
```

Add the two endpoints (after the `metrics` endpoint, before `return app`):

```python
    @app.post("/learn/commit")
    def learn_commit(body: dict) -> dict:
        collector.commit(list(body.get("accept", [])))
        return collector.snapshot(learn_enabled=app.state.loop.learn_enabled)

    @app.post("/learn/discard")
    def learn_discard(body: dict) -> dict:
        ids = body.get("ids")
        if ids is None:
            collector.discard_all()
        else:
            collector.discard(list(ids))
        return collector.snapshot(learn_enabled=app.state.loop.learn_enabled)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_recognizer_app.py -v`
Expected: PASS (existing + 3 new)

- [ ] **Step 5: Commit**

```bash
git add src/common/config.py src/recognizer/app.py tests/test_recognizer_app.py
git commit -m "$(printf 'feat(learning): recognizer control + /learn endpoints + startup load\n\nCo-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>')"
```

---

### Task 6: Web backend — collector slot, ingest allow, `/learn` proxies, health field

Let the web tier accept, store, and re-broadcast `learning` telemetry, forward commit/discard to the recognizer, and expose the `learn` flag in `/health`.

**Files:**
- Modify: `src/web/collector.py`
- Modify: `src/web/app.py`
- Modify: `src/web/health.py`
- Test: `tests/test_web_collector.py` (add), `tests/test_web_app.py` (add; create if absent)

**Interfaces:**
- Consumes: recognizer `/learn/commit`, `/learn/discard` (Task 5).
- Produces: `Collector.snapshot()["learning"]`; web `POST /learn/commit`, `POST /learn/discard`; `HealthAggregator.forward_post(path, body) -> dict`; `_recognizer` dict includes `"learn"`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_web_collector.py  (append; keep existing tests)
from web.collector import Collector


def test_collector_stores_and_snapshots_learning():
    c = Collector()
    item = {"type": "learning", "ts": 1.0, "learn_enabled": True, "studying": False,
            "pending": [], "negatives": 0,
            "learned": {"gallery_size": 3, "committed": 0, "metric": 0.0,
                        "has_learned_file": False}}
    c.record(item)
    assert c.snapshot()["learning"] == item


def test_collector_learning_defaults_none():
    assert Collector().snapshot()["learning"] is None
```

```python
# tests/test_web_app.py  (append; keep existing tests. Create with these imports
# if the file does not exist.)
from fastapi.testclient import TestClient

from web.app import create_app
from web.collector import Collector


class _FakeAgg:
    def __init__(self):
        self.calls = []

    async def gather(self, n):
        return {"ts": 0.0, "services": []}

    async def post_control(self, patch):
        return patch

    async def forward_post(self, path, body):
        self.calls.append((path, body))
        return {"pending": [], "negatives": 0,
                "learned": {"gallery_size": 1, "committed": 0, "metric": 0.0,
                            "has_learned_file": False},
                "learn_enabled": True, "studying": False}


def test_ingest_accepts_learning():
    col = Collector()
    app = create_app(collector=col, aggregator=_FakeAgg())
    client = TestClient(app)
    item = {"type": "learning", "ts": 2.0, "learn_enabled": True, "studying": True,
            "pending": [], "negatives": 1,
            "learned": {"gallery_size": 2, "committed": 1, "metric": 0.5,
                        "has_learned_file": True}}
    client.post("/ingest", json=item)
    assert col.snapshot()["learning"]["studying"] is True


def test_learn_commit_proxies():
    agg = _FakeAgg()
    client = TestClient(create_app(collector=Collector(), aggregator=agg))
    snap = client.post("/learn/commit", json={"accept": ["s1"]}).json()
    assert agg.calls == [("/learn/commit", {"accept": ["s1"]})]
    assert "learned" in snap


def test_learn_discard_proxies():
    agg = _FakeAgg()
    client = TestClient(create_app(collector=Collector(), aggregator=agg))
    client.post("/learn/discard", json={})
    assert agg.calls == [("/learn/discard", {})]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_web_collector.py -k learning tests/test_web_app.py -k "learning or learn_" -v`
Expected: FAIL (`KeyError: 'learning'` / 404 on `/learn/commit`)

- [ ] **Step 3: Implement**

In `src/web/collector.py`, add `self._learning = None` in `__init__`, a branch in
`record`, and the key in `snapshot`:

```python
    def __init__(self, max_events: int = 200, max_logs: int = 500,
                 max_detections: int = 20):
        self._events = deque(maxlen=max_events)
        self._logs = deque(maxlen=max_logs)
        self._detections = deque(maxlen=max_detections)
        self._frame = None
        self._learning = None

    def record(self, item: dict) -> None:
        kind = item.get("type")
        if kind == "log":
            self._logs.append(item)
        elif kind == "event":
            self._events.append(item)
        elif kind == "frame":
            self._frame = item
        elif kind == "detection":
            self._detections.append(item)
        elif kind == "learning":
            self._learning = item
        # unknown types are ignored

    def snapshot(self) -> dict:
        return {"type": "snapshot", "events": list(self._events),
                "logs": list(self._logs), "frame": self._frame,
                "detections": list(self._detections), "learning": self._learning}
```

In `src/web/app.py`, extend `_ALLOWED` (line 20):

```python
_ALLOWED = {"log", "event", "frame", "detection", "learning"}
```

and add the two proxy endpoints after the `control` endpoint (~line 119):

```python
    @app.post("/learn/commit")
    async def learn_commit(body: dict) -> dict:
        try:
            return await aggregator.forward_post("/learn/commit", body)
        except Exception:
            raise HTTPException(status_code=502, detail="recognizer unreachable")

    @app.post("/learn/discard")
    async def learn_discard(body: dict) -> dict:
        try:
            return await aggregator.forward_post("/learn/discard", body)
        except Exception:
            raise HTTPException(status_code=502, detail="recognizer unreachable")
```

In `src/web/health.py`, add the `forward_post` helper (after `post_control`, ~line 52):

```python
    async def forward_post(self, path: str, body: dict) -> dict:
        """Forward a POST to the recognizer (used by /learn/*) and return its JSON."""
        url = f"{self.recognizer_url}{path}"
        if self._client is not None:
            resp = await self._client.post(url, json=body, timeout=_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.post(url, json=body)
            resp.raise_for_status()
            return resp.json()
```

and add `"learn"` to the `_recognizer` success dict (after the `detect` line, ~line 63):

```python
                "learn": bool(status.get("learn", False)),
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_web_collector.py tests/test_web_app.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/web/collector.py src/web/app.py src/web/health.py tests/test_web_collector.py tests/test_web_app.py
git commit -m "$(printf 'feat(learning): web learning slot, /learn proxies, health learn flag\n\nCo-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>')"
```

---

### Task 7: Frontend types + telemetry socket learning state

Teach the browser telemetry layer about the `learning` message and snapshot key.

**Files:**
- Modify: `src/web/frontend/src/types.ts`
- Modify: `src/web/frontend/src/hooks/useTelemetrySocket.ts`
- Test: `src/web/frontend/src/hooks/__tests__/useTelemetrySocket.test.ts` (add cases)

**Interfaces:**
- Produces: `LearningItem`, `PendingSample`, `LearnedStats` types; `TelemetryState.learning: LearningItem | null`.

- [ ] **Step 1: Write the failing test**

```ts
// src/web/frontend/src/hooks/__tests__/useTelemetrySocket.test.ts  (append cases)
// Reuse the existing FakeSocket/harness in this file. Add:

it("hydrates learning from snapshot and updates on learning messages", () => {
  const view = renderHook(() => useTelemetrySocket(make));
  const learned = { gallery_size: 3, committed: 1, metric: 0.5, has_learned_file: true };
  act(() => {
    socket.emitMessage({
      type: "snapshot", events: [], logs: [], frame: null, detections: [],
      learning: { type: "learning", ts: 1, source: "recognizer", learn_enabled: true,
        studying: false, pending: [], negatives: 0, learned },
    });
  });
  expect(view.result.current.learning?.learned.committed).toBe(1);
  act(() => {
    socket.emitMessage({
      type: "learning", ts: 2, source: "recognizer", learn_enabled: true,
      studying: true, pending: [{ id: "s1", thumb: "x", confidence: 0.9, novelty: 0.2 }],
      negatives: 4, learned,
    });
  });
  expect(view.result.current.learning?.studying).toBe(true);
  expect(view.result.current.learning?.pending.length).toBe(1);
});
```

(If the existing test file’s socket harness uses different names, match them —
the assertion behavior is what matters: snapshot sets `learning`, a `learning`
message replaces it.)

- [ ] **Step 2: Run test to verify it fails**

Run: `cd src/web/frontend && npx vitest run src/hooks/__tests__/useTelemetrySocket.test.ts`
Expected: FAIL (`learning` is undefined on the returned state)

- [ ] **Step 3: Implement**

In `src/web/frontend/src/types.ts`, add:

```ts
export interface PendingSample {
  id: string;
  thumb: string;
  confidence: number;
  novelty: number;
}

export interface LearnedStats {
  gallery_size: number;
  committed: number;
  metric: number;
  has_learned_file: boolean;
}

export interface LearningItem {
  type: "learning";
  ts: number;
  source: string;
  learn_enabled: boolean;
  studying: boolean;
  pending: PendingSample[];
  negatives: number;
  learned: LearnedStats;
}
```

Extend `Snapshot` and `WsMessage`:

```ts
export interface Snapshot {
  type: "snapshot";
  events: Prediction[];
  logs: LogItem[];
  frame: FrameItem | null;
  detections: DetectionItem[];
  learning: LearningItem | null;
}

export type WsMessage =
  | Prediction | LogItem | FrameItem | DetectionItem | LearningItem | Snapshot;
```

In `src/web/frontend/src/hooks/useTelemetrySocket.ts`:

```ts
// add to imports:
import type { /* …existing… */ LearningItem } from "../types";

// add state (with the other useState calls):
const [learning, setLearning] = useState<LearningItem | null>(null);

// in apply(), snapshot case — add:
setLearning(msg.learning ?? null);

// add a new case:
case "learning":
  setLearning(msg);
  break;

// extend the interface + return:
export interface TelemetryState {
  status: ConnStatus;
  events: Prediction[];
  logs: LogItem[];
  frame: FrameItem | null;
  detections: DetectionItem[];
  learning: LearningItem | null;
}
// …
return { status, events, logs, frame, detections, learning };
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd src/web/frontend && npx vitest run src/hooks/__tests__/useTelemetrySocket.test.ts`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/web/frontend/src/types.ts src/web/frontend/src/hooks/useTelemetrySocket.ts src/web/frontend/src/hooks/__tests__/useTelemetrySocket.test.ts
git commit -m "$(printf 'feat(learning): frontend learning types + telemetry socket state\n\nCo-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>')"
```

---

### Task 8: Learn switch, studying pill, learning tab route

The always-visible controls: a `learn` toggle (disabled unless recognition is on), a header studying pill, and the `learning` tab in the header nav.

**Files:**
- Modify: `src/web/frontend/src/components/ControlToggles.tsx`
- Modify: `src/web/frontend/src/components/Header.tsx`
- Modify: `src/web/frontend/src/health.ts`
- Create: `src/web/frontend/src/components/StudyingPill.tsx`
- Test: `src/web/frontend/src/components/__tests__/controltoggles.test.tsx` (add case), `src/web/frontend/src/components/__tests__/StudyingPill.test.tsx` (create)

**Interfaces:**
- Consumes: `LearningItem` (Task 7); `ServiceHealth.learn`.
- Produces: `ControlState` gains `learn`; `<StudyingPill learning={…} />`; `Header` `View` includes `"learning"`.

- [ ] **Step 1: Write the failing tests**

```tsx
// src/web/frontend/src/components/__tests__/StudyingPill.test.tsx
import { render, screen } from "@testing-library/react";
import { describe, it, expect } from "vitest";
import { StudyingPill } from "../StudyingPill";
import type { LearningItem } from "../../types";

const base: LearningItem = {
  type: "learning", ts: 0, source: "recognizer", learn_enabled: true,
  studying: false, pending: [], negatives: 0,
  learned: { gallery_size: 1, committed: 0, metric: 0, has_learned_file: false },
};

describe("StudyingPill", () => {
  it("renders nothing when learning is off", () => {
    const { container } = render(
      <StudyingPill learning={{ ...base, learn_enabled: false }} />);
    expect(container).toBeEmptyDOMElement();
  });

  it("shows pending count and studying state", () => {
    render(<StudyingPill learning={{
      ...base, studying: true,
      pending: [{ id: "s1", thumb: "x", confidence: 0.9, novelty: 0.2 }],
    }} />);
    expect(screen.getByRole("status", { name: "studying" })).toHaveTextContent("1");
  });
});
```

```tsx
// controltoggles.test.tsx  (append a case)
it("disables the learn toggle when recognition is off", () => {
  render(
    <ControlToggles
      recognizer={{ name: "recognizer", up: true, capture: true,
        recognize: false, learn: false } as ServiceHealth}
      postControl={async (p) => ({ capture: true, recognize: false,
        detect: false, learn: false, ...p })}
    />,
  );
  expect(screen.getByRole("button", { name: "Adaptive learning" })).toBeDisabled();
});
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd src/web/frontend && npx vitest run src/components/__tests__/StudyingPill.test.tsx src/components/__tests__/controltoggles.test.tsx`
Expected: FAIL (cannot find `../StudyingPill`; no "Adaptive learning" button)

- [ ] **Step 3: Implement**

In `src/web/frontend/src/health.ts`, add to `ServiceHealth`:

```ts
  learn?: boolean;
```

Create `src/web/frontend/src/components/StudyingPill.tsx`:

```tsx
import type { LearningItem } from "../types";

export function StudyingPill({ learning }: { learning: LearningItem | null }) {
  if (!learning?.learn_enabled) return null;
  const pending = learning.pending.length;
  const studying = learning.studying;
  return (
    <span
      role="status"
      aria-label="studying"
      className={`text-xs px-2 py-[2px] rounded-[10px] ${
        studying ? "bg-[#373] animate-pulse" : "bg-[#345]"
      }`}
    >
      {studying ? "studying…" : "learning"} · {pending} pending
    </span>
  );
}
```

In `src/web/frontend/src/components/ControlToggles.tsx`, add `learn` to
`ControlState`, the optimistic state, the effect, and a fourth toggle:

```tsx
export interface ControlState {
  capture: boolean;
  recognize: boolean;
  detect: boolean;
  learn: boolean;
}
```

```tsx
  const healthLearn = !!recognizer?.learn;
  // …
  const detect = pending.detect ?? healthDetect;
  const learn = pending.learn ?? healthLearn;
```

In the effect body add:

```tsx
      if (p.learn !== undefined && healthLearn === p.learn) delete next.learn;
```

and add `healthLearn` to the effect deps array:

```tsx
  }, [healthCapture, healthRecognize, healthDetect, healthLearn]);
```

Add the toggle (after the Object detection toggle):

```tsx
      <Toggle label="Adaptive learning" on={learn} disabled={!up || !capture || !recognize}
              onClick={() => toggle({ learn: !learn })} />
```

In `src/web/frontend/src/components/Header.tsx`, extend the `View` type and tab list:

```tsx
type View = "live" | "metrics" | "pipeline" | "learning";
```

```tsx
          {(["live", "metrics", "pipeline", "learning"] as const).map((v) => (
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd src/web/frontend && npx vitest run src/components/__tests__/StudyingPill.test.tsx src/components/__tests__/controltoggles.test.tsx`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/web/frontend/src/components/ControlToggles.tsx src/web/frontend/src/components/Header.tsx src/web/frontend/src/health.ts src/web/frontend/src/components/StudyingPill.tsx src/web/frontend/src/components/__tests__/StudyingPill.test.tsx src/web/frontend/src/components/__tests__/controltoggles.test.tsx
git commit -m "$(printf 'feat(learning): learn switch, studying pill, learning tab route\n\nCo-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>')"
```

---

### Task 9: Learning view + App integration

The Learning tab (pending tray with thumbnails + per-item reject, Commit / Discard-all, learned stats) and wiring it — plus the pill and learn toggle — into `App`.

**Files:**
- Create: `src/web/frontend/src/components/LearningView.tsx`
- Modify: `src/web/frontend/src/App.tsx`
- Test: `src/web/frontend/src/components/__tests__/LearningView.test.tsx` (create)

**Interfaces:**
- Consumes: `LearningItem`, `PendingSample` (Task 7); `StudyingPill` (Task 8); `useTelemetrySocket().learning`.
- Produces: `<LearningView learning={…} onReject={(id)=>…} onCommit={(ids)=>…} onDiscardAll={()=>…} />`.

- [ ] **Step 1: Write the failing test**

```tsx
// src/web/frontend/src/components/__tests__/LearningView.test.tsx
import { render, screen, fireEvent } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import { LearningView } from "../LearningView";
import type { LearningItem } from "../../types";

const learning: LearningItem = {
  type: "learning", ts: 0, source: "recognizer", learn_enabled: true, studying: false,
  pending: [
    { id: "s1", thumb: "AAAA", confidence: 0.91, novelty: 0.22 },
    { id: "s2", thumb: "BBBB", confidence: 0.88, novelty: 0.31 },
  ],
  negatives: 5,
  learned: { gallery_size: 4, committed: 2, metric: 0.83, has_learned_file: true },
};

describe("LearningView", () => {
  it("renders pending thumbnails and learned stats", () => {
    render(<LearningView learning={learning} onReject={() => {}} onCommit={() => {}}
                         onDiscardAll={() => {}} />);
    expect(screen.getAllByRole("img")).toHaveLength(2);
    expect(screen.getByText(/gallery: 4/i)).toBeInTheDocument();
    expect(screen.getByText(/committed: 2/i)).toBeInTheDocument();
  });

  it("rejects a single candidate and commits the kept ids", () => {
    const onReject = vi.fn();
    const onCommit = vi.fn();
    render(<LearningView learning={learning} onReject={onReject} onCommit={onCommit}
                         onDiscardAll={() => {}} />);
    fireEvent.click(screen.getAllByRole("button", { name: "reject" })[0]);
    expect(onReject).toHaveBeenCalledWith("s1");
    fireEvent.click(screen.getByRole("button", { name: /commit/i }));
    expect(onCommit).toHaveBeenCalledWith(["s1", "s2"]);
  });

  it("shows an idle message with no pending", () => {
    render(<LearningView learning={{ ...learning, pending: [] }} onReject={() => {}}
                         onCommit={() => {}} onDiscardAll={() => {}} />);
    expect(screen.getByText(/no candidates/i)).toBeInTheDocument();
  });
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd src/web/frontend && npx vitest run src/components/__tests__/LearningView.test.tsx`
Expected: FAIL (cannot find `../LearningView`)

- [ ] **Step 3: Implement**

Create `src/web/frontend/src/components/LearningView.tsx`:

```tsx
import type { LearningItem } from "../types";

export function LearningView({
  learning,
  onReject,
  onCommit,
  onDiscardAll,
}: {
  learning: LearningItem | null;
  onReject: (id: string) => void;
  onCommit: (ids: string[]) => void;
  onDiscardAll: () => void;
}) {
  const pending = learning?.pending ?? [];
  const learned = learning?.learned;
  return (
    <div className="p-[12px] text-[#ddd]">
      <div className="flex items-center gap-3 mb-[10px] text-[12px] text-[#9ab]">
        <span>gallery: {learned?.gallery_size ?? 0}</span>
        <span>committed: {learned?.committed ?? 0}</span>
        <span>accuracy: {((learned?.metric ?? 0) * 100).toFixed(0)}%</span>
        <span>negatives: {learning?.negatives ?? 0}</span>
        <span>{learned?.has_learned_file ? "learned file ✓" : "no learned file"}</span>
      </div>
      {pending.length === 0 ? (
        <p className="text-[#666] text-[13px]">no candidates pending — turn on Adaptive
          learning and let it watch.</p>
      ) : (
        <>
          <div className="flex flex-wrap gap-[8px] mb-[10px]">
            {pending.map((p) => (
              <div key={p.id}
                   className="w-[140px] bg-[#1b1b1b] border border-[#303030] rounded-[6px] overflow-hidden">
                <img alt={`candidate ${p.id}`}
                     src={`data:image/jpeg;base64,${p.thumb}`}
                     className="w-full h-[80px] object-cover bg-black" />
                <div className="px-[6px] py-[2px] text-[10px] text-[#9ab]">
                  conf {p.confidence.toFixed(2)} · nov {p.novelty.toFixed(2)}
                </div>
                <button type="button" aria-label="reject" onClick={() => onReject(p.id)}
                        className="w-full text-[10px] py-[2px] bg-[#733] text-[#fee]">
                  reject
                </button>
              </div>
            ))}
          </div>
          <div className="flex gap-[8px]">
            <button type="button" onClick={() => onCommit(pending.map((p) => p.id))}
                    className="px-3 py-[3px] rounded-[6px] bg-[#373] text-[#dfe] text-[12px]">
              Commit {pending.length}
            </button>
            <button type="button" onClick={onDiscardAll}
                    className="px-3 py-[3px] rounded-[6px] bg-[#555] text-[#eee] text-[12px]">
              Discard all
            </button>
          </div>
        </>
      )}
    </div>
  );
}
```

In `src/web/frontend/src/App.tsx`, add imports, fetch helpers, socket field, pill,
and the learning view. Specifically:

```tsx
import { LearningView } from "./components/LearningView";
import { StudyingPill } from "./components/StudyingPill";
```

Add the fetch helpers next to `postControl`:

```tsx
async function postLearn(path: string, body: unknown): Promise<void> {
  await fetch(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
}
```

Widen the view state and read `learning` from the socket:

```tsx
  const [view, setView] = useState<"live" | "metrics" | "pipeline" | "learning">("live");
  const { status, events, logs, frame, detections, learning } = useTelemetrySocket();
```

Render the pill alongside the toggles (in the `Header` children slot):

```tsx
      <Header status={status} view={view} onViewChange={setView}>
        <div className="flex items-center gap-2">
          <StudyingPill learning={learning} />
          <ControlToggles recognizer={recognizer} postControl={postControl} />
        </div>
      </Header>
```

Add the learning branch to the view switch (after the `pipeline` branch):

```tsx
      ) : view === "learning" ? (
        <LearningView
          learning={learning}
          onReject={(id) => postLearn("/learn/discard", { ids: [id] })}
          onCommit={(ids) => postLearn("/learn/commit", { accept: ids })}
          onDiscardAll={() => postLearn("/learn/discard", {})}
        />
      ) : (
```

(The existing `view === "live" ? (...) : view === "metrics" ? (...) : (Pipeline)`
chain becomes `live ? … : metrics ? … : learning ? … : Pipeline`.)

- [ ] **Step 4: Run test to verify it passes**

Run: `cd src/web/frontend && npx vitest run src/components/__tests__/LearningView.test.tsx`
Expected: PASS

- [ ] **Step 5: Run both full suites**

Run: `make test && make web-test`
Expected: PASS (all backend + frontend tests)

- [ ] **Step 6: Commit**

```bash
git add src/web/frontend/src/components/LearningView.tsx src/web/frontend/src/App.tsx src/web/frontend/src/components/__tests__/LearningView.test.tsx
git commit -m "$(printf 'feat(learning): Learning tab view + App integration\n\nCo-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>')"
```

---

## Notes for the implementer

- **Do not touch `common/matching.py::predict`** — Tier B is display-only; the
  `is_me` rule stays exactly as it is. Tier A works purely by adding rows to the
  `Reference` (the matcher already takes the min distance over all rows).
- **Frontend socket harness:** Task 7's test reuses whatever fake-socket helper
  already exists in `useTelemetrySocket.test.ts`. Read that file first and match
  its `act`/emit pattern rather than inventing a new one.
- **`make dashboard` rebuilds** the recognizer + web images, so a full manual
  smoke test is: `make dashboard`, turn on Video Capture → AI Recognizer →
  Adaptive learning, and watch the Learning tab fill, then Commit.
- Each task ends green and committed; run the named test command before moving on.
