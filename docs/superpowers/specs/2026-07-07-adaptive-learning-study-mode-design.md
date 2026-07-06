# Adaptive Learning ("Study Mode") — Design Spec

Design spec · 2026-07-07 · Status: approved (pending implementation plan)

## Context

The dashboard recognizes the enrolled user against a **frozen** set of reference
embeddings produced by an offline batch step (`make enroll` / `make enroll-webcam`
→ [`src/enroll/core.py`](../../../src/enroll/core.py)). At runtime the recognizer
loads that `.npz` artifact and does **inference only** — it never learns from the
live stream. The user asked to "display whether the LLM is studying while it
watches the stream."

Live weight-level training is out of scope and infeasible here, for four
independent reasons: (1) the face model is a pre-trained ONNX graph run through
**onnxruntime, an inference-only engine** — no autograd/optimizer; (2) fine-tuning
a face embedder on a single identity (one positive class, no diverse negatives)
collapses the general embedding space rather than sharpening it — which is exactly
why recognition works by *enrolling* embeddings, not per-user training; (3)
backprop through a ResNet-scale net in real time is far beyond a CPU-only box
already running inference at ~1–2 fps; (4) recognition quality here is bounded by
the *matching* against reference embeddings, not the frozen weights.

The achievable, honest form of "studying" is therefore **not** CNN retraining but
learning at the data/matching layer, in two composed tiers:

- **Tier A — gallery augmentation:** grow the user's set of reference embeddings
  from high-confidence live frames (new poses/lighting/expressions), making
  recognition more robust.
- **Tier B — adaptive classifier:** from the same collected samples plus
  confidently-not-you samples, periodically **fit a small on-top model** (adaptive
  threshold + positive centroid) and report a separation/quality metric — genuine
  parameter learning on live-collected data.

Learning is **auto-capture, manual-commit**: candidates accumulate continuously
(behind a switch) but change nothing until the user reviews thumbnails and commits.

## Goal

Add an optional online-learning subsystem that, while watching the stream,
auto-captures high-confidence candidate samples of the user, lets the user review
(thumbnails, per-item reject) and commit them, then (A) augments the reference
gallery and (B) refits a small adaptive classifier — persisting committed learning
to a **separate** artifact — and surfaces the whole process in a dedicated
"Learning" dashboard tab plus a header "studying" pill.

## Non-goals

- **No CNN training / fine-tuning** — infeasible on CPU/onnxruntime (see Context).
- **No change to the detect-me decision rule from Tier B (v1).** Tier B is
  **display/metric-only**; the `is_me` threshold logic is untouched. (Defaulted
  decision — the user was protective of the detect-me pipeline. Upgrade path in
  "Open decisions" below.)
- **No change to the object-detection or describe pipelines.**
- **No mutation of the base enrolled artifact** — committed learning goes to a
  separate `learned.npz`, fully reversible by deleting it.
- **No multi-face bookkeeping** — the recognizer processes one face per frame
  (largest); negatives come from frames confidently classified not-you.
- **No auto-commit** — nothing enters the model without an explicit user commit.

## How learning affects recognition (v1)

- **Tier A feeds recognition (safe).** Committed positive embeddings are appended
  to the live `Reference`. The existing matcher already decides via *min distance
  to any* reference embedding ([`matching.py:45`](../../../src/common/matching.py)),
  so more reference points improve robustness with **no change to the threshold
  rule**.
- **Tier B is display-only (v1).** The fitted adaptive threshold + metric are
  computed and shown, but do **not** override the recognition threshold. This keeps
  the detect-me decision rule identical to today.

## Architecture

Three new units with clear boundaries, plus additive wiring to existing rails
(control → capture loop, telemetry → collector → `/ws` → panes).

### New backend units

**`src/common/adaptive.py`** — pure classifier fit, no I/O, no framework.
- `fit_adaptive(positives: np.ndarray, negatives: np.ndarray) -> AdaptiveModel`
  where `AdaptiveModel` is a dataclass `{centroid: np.ndarray, threshold: float,
  metric: float, n_pos: int, n_neg: int}`.
- Threshold: the cosine-distance value (probe → positive centroid, or probe →
  nearest positive) that best separates the positive vs negative distance
  distributions — implemented as the midpoint of the two class means, clamped to
  `[0, 2]`. `metric`: a separation score in `[0, 1]` = fraction of collected
  samples correctly classified at that threshold (0.0 when a class is empty).
- Fully unit-testable with synthetic vectors; deterministic (no RNG).

**`src/recognizer/learning.py`** — `SampleCollector` (gating + buffers) and
`learned.npz` persistence.
- Construction: `SampleCollector(gallery_threshold, novelty_threshold,
  negative_threshold, pending_cap=50, negatives_cap=200)`.
- `consider(pred: Prediction, emb: np.ndarray, thumb_jpeg_b64: str) -> bool`:
  - **Positive candidate** when `pred.has_face and pred.is_me and pred.distance
    <= gallery_threshold` (stricter than the recognition threshold) **and** the
    embedding is **novel**: min cosine distance to (current gallery ∪ pending
    positives) `>= novelty_threshold`. On accept, append
    `PendingSample{id, emb, thumb, confidence, novelty}` (bounded by `pending_cap`,
    drop-oldest). Returns `True` when a candidate was captured ("studying now").
  - **Negative sample** when `pred.has_face and not pred.is_me and pred.distance
    >= negative_threshold`: append `emb` to a bounded negatives ring
    (`negatives_cap`, no thumbnail, no review).
- `pending() -> list[PendingSample]`, `discard(ids: list[str]) -> None`,
  `discard_all() -> None`.
- `commit(accept_ids: list[str]) -> CommitResult`: move accepted pending
  embeddings into the learned-gallery list, drop the rest of pending, refit the
  `AdaptiveModel` from (base gallery ∪ learned) positives + negatives, persist to
  `learned.npz`, and return `{committed: int, gallery_size: int, model:
  AdaptiveModel}`.
- Persistence: `save(path)` writes learned embeddings + model params to
  `learned.npz`; `load(path)` restores them. On recognizer startup, if
  `learned.npz` exists beside the base artifact, its embeddings are appended to
  the `Reference` (Tier A) and the model is restored (Tier B display).
- Thread-safety: a lock guards pending/negatives/model, mirroring `Recognizer`.

**Embedding access (integration).** Learning needs the embedding the recognition
pass already computed — no second inference. `Recognizer.process_frame` currently
discards `emb` after `predict`. Add `Recognizer.embed_and_predict(frame) ->
tuple[Prediction, Optional[np.ndarray]]` that returns both; `process_frame` becomes
a thin wrapper returning only the `Prediction` (existing callers/tests unchanged).
The capture loop calls `embed_and_predict` when learning is enabled.

### Capture-loop wiring

`src/recognizer/capture_loop.py` gains a `learn_enabled` flag (alongside
`capture_enabled` / `recognize_enabled` / `detect_enabled`) and a `collector:
Optional[SampleCollector]`. Inside the existing `recognize_enabled` block of
`_consume` (learning **requires recognition on** — that's where the embedding comes
from), when `learn_enabled and collector is not None`:
```
pred, emb = self.recognizer.embed_and_predict(frame)
# ... existing recognition telemetry/logging using pred ...
if self.learn_enabled and emb is not None:
    studying = self.collector.consider(pred, emb, encode_thumbnail(frame))
    telemetry.push_learning(self.collector.snapshot(studying=studying))
```
The candidate thumbnail reuses the existing `encode_thumbnail(frame)` path (the
same one behind frame/detection telemetry) — a whole-frame thumbnail, not a
face crop; a dedicated face crop is a deferred refinement, not v1.
No new control flow beyond the guarded call; a collector exception is swallowed
like the detection block's (never kills the loop).

### Web + telemetry

- **New telemetry type `learning`** (added to `common/telemetry.py`:
  `learning_envelope(...)` + `push_learning(state)`), carrying
  `{learn_enabled, studying, pending: [{id, thumb, confidence, novelty}],
  negatives: int, learned: {gallery_size, committed, metric, has_learned_file}}`.
- **Collector** (`src/web/collector.py`): store the latest `learning` item under a
  new `learning` key; `record` handles `type == "learning"`; `snapshot()` includes
  it (so a reconnecting client renders immediately). Add `"learning"` to the web
  `/ingest` `_ALLOWED` set.
- **Control**: `learn` added to the recognizer `POST /control` payload and to the
  web `/control` proxy (existing `HealthAggregator.post_control` forwards it).
- **New proxy endpoints** on the web app: `POST /learn/commit` (body
  `{accept: [ids]}`) and `POST /learn/discard` (body `{ids?: [ids]}` — omit `ids`
  to discard all), each forwarding to matching recognizer endpoints
  `POST /learn/commit` and `POST /learn/discard`, which call
  `SampleCollector.commit` / `discard`. Both return the updated learning snapshot.

### Frontend

- **`ControlToggles`**: add a `learn` switch beside detect/recognize (disabled with
  a tooltip when recognition is off, since learning depends on it).
- **Header pill**: "studying" state (pulses when `studying` true) + pending count.
- **`LearningView.tsx`** (new tab beside Metrics/Pipeline, via the existing
  `view` switch in `App.tsx`):
  - **Pending tray**: thumbnail card per pending positive (confidence + novelty);
    per-item **Reject** (calls `/learn/discard` with that id); **Commit** (calls
    `/learn/commit` with the kept ids) and **Discard all**.
  - **Learned panel**: gallery size, committed count, classifier `metric` (with a
    small trend of recent values held in client state), and learned-file status.
- **`useTelemetrySocket`**: surface `learning` from snapshot + live `learning`
  messages; `App.tsx` passes it to the header pill and `LearningView`.

## Data flow

`recognizer.SampleCollector.consider` (per recognized frame, when `learn_enabled`)
→ `telemetry.push_learning` → `TelemetryClient` queue → HTTP `POST /ingest` →
`Collector` (`learning` slot) → `/ws` broadcast → `useTelemetrySocket` → header pill
+ `LearningView`. Commit/reject travel the other way: browser → web `/learn/*`
proxy → recognizer `/learn/*` → `SampleCollector` → new snapshot broadcast.

## Safety / gating (summary)

- Positives captured only above a **learn threshold stricter than recognition**
  and passing a **novelty** gate → no near-duplicate spam, resists borderline
  matches.
- Negatives only from **confident not-you** frames.
- **Manual commit** is the final gate — nothing enters the model unreviewed.
- Bounded buffers (pending 50, negatives 200) — no unbounded growth.
- **Separate `learned.npz`** — base enrollment untouched; delete to fully undo.
- Tier B **display-only** in v1 — the detect-me rule cannot regress.

## Error handling

- Collector calls in the loop are wrapped so a failure never kills capture (matches
  the detection block's existing swallow).
- `learned.npz` load failure logs a warning and proceeds with base enrollment only
  (learning simply starts empty), mirroring the object-detector's graceful-degrade.
- Commit with no pending, or fit with an empty class, returns a well-formed
  snapshot with `metric = 0.0` rather than raising.
- Web `/learn/*` proxies degrade like `/control`: a recognizer timeout returns a
  non-200 the UI surfaces; the recognizer stays authoritative.

## Testing

**Backend (pytest):**
- `adaptive.fit_adaptive`: separable positives/negatives → threshold between the
  class means, `metric == 1.0`; overlapping clouds → `metric < 1.0`; an empty class
  → `metric == 0.0` and no raise.
- `SampleCollector.consider`: a strict-confident novel "me" `Prediction` →
  captured (returns True, pending grows); a "me" within recognition threshold but
  **above** the learn threshold → not captured; a near-duplicate of an existing
  sample (below novelty) → not captured; a confident not-me → negatives grows, no
  pending; `has_face=False` → nothing. Buffer caps enforced (drop-oldest).
- `SampleCollector.commit`: accepted ids move to gallery, others dropped; refit
  updates the model; `save`/`load` round-trips embeddings + model params through a
  `tmp_path` `learned.npz`.
- Startup load: a recognizer built with a present `learned.npz` has its `Reference`
  extended by the learned embeddings (Tier A) and a restored model (Tier B).
- Capture loop (`caplog`/fakes): `learn_enabled` on + recognize on → a `learning`
  telemetry push per recognized frame using the fake collector's snapshot;
  `learn_enabled` off → none; learning with recognize **off** → none (no embedding).
- `embed_and_predict` returns `(Prediction, emb)`; `process_frame` still returns
  just `Prediction` (existing tests unchanged).
- Web: `/ingest` accepts a `learning` item and `snapshot()` includes it;
  `/learn/commit` and `/learn/discard` forward to a fake recognizer and return the
  snapshot.

**Frontend (vitest/RTL):**
- `LearningView`: renders pending thumbnails with confidence/novelty; Reject calls
  `/learn/discard` with the id; Commit posts the kept ids; empty tray shows an
  idle state; learned panel renders stats + metric.
- Header pill: shows pending count; pulses when `studying` true.
- `ControlToggles`: `learn` switch disabled when recognition is off.
- `useTelemetrySocket`: hydrates `learning` from snapshot and updates on live
  `learning` messages.

## Acceptance criteria

1. With **Adaptive learning** on (recognition on), high-confidence novel frames of
   the user accumulate as pending candidates visible in the Learning tab with
   thumbnails; the header pill shows "studying" + a pending count.
2. The user can reject individual candidates and Commit the rest (or Discard all).
3. On commit, learned embeddings extend the reference gallery (Tier A) and the
   adaptive classifier refits, its metric shown and trending; committed learning is
   written to a **separate** `learned.npz` and restored on restart.
4. The base enrolled artifact and the detect-me decision rule are unchanged; object
   detection, describe, and existing recognition behavior are unaffected.
5. Learning is inert unless both recognition and the learn switch are on; deleting
   `learned.npz` fully reverts learning.
6. Both suites pass: `make test` (Python) and `make web-test` (frontend).

## Open decisions (defaulted)

- **Tier B → recognition feedback:** defaulted to **display-only** in v1 (detect-me
  rule untouched). Upgrade path: a later switch could let the fitted adaptive
  threshold override the static recognition threshold once the metric clears a bar
  — additive, no rework of the collection/commit machinery.
- **Negative source:** v1 uses single-face confident-not-me frames only. Multi-face
  negatives (a stranger while you're also in frame) are deferred.

## Risks

- **Poisoning** — mitigated by the strict learn threshold, novelty gate, and manual
  commit; the separate reversible file bounds blast radius.
- **Thumbnail payload** — the `learning` envelope carries pending thumbnails
  (base64), bounded by `pending_cap` (50); it reuses the existing frame/detection
  thumbnail encoding and rides the bounded 256-slot telemetry queue.
- **Scope** — this is a large feature (three backend units + telemetry/collector/
  control wiring + a new frontend tab). Cohesive enough for one spec; the plan
  sequences it into independently testable tasks.
