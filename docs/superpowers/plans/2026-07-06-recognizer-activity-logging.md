# Recognizer Activity Logging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the recognizer emit verbose INFO activity logs — per-frame recognition results, per-cycle object-detection summaries, and each describe caption — so the existing Logs pane shows a live feed.

**Architecture:** Purely additive `logging.getLogger("recognizer").info(...)` calls in the capture loop and describe trigger. Records ride the existing `TelemetryLogHandler` → `/ingest` → `/ws` → Logs pane (`source: "recognizer"`). No telemetry/collector/frontend changes.

**Tech Stack:** Python `logging`; pytest `caplog`.

## Global Constraints

- **Verbose:** log every recognition frame and every detection cycle — no throttling/dedup.
- **Recognition lines (exact):** `me ✓ conf=%.2f dist=%.2f` (has_face & is_me) · `not-me dist=%.2f` (has_face & not is_me) · `no face` (not has_face).
- **Detection line:** `objects: <summary>` where summary = `summarize_detections(boxes)`.
- **`summarize_detections` (exact):** `[]` → `"none"`; otherwise counts per label joined as `"N× label"` (using the `×` U+00D7 multiplication sign), ordered by count descending then label ascending. Example: `[person, person, bus]` → `"2× person, 1× bus"`.
- **Describe:** `describe: <caption>` on success; the existing failure `print` becomes `warning("describe failed: %s", exc)`.
- **Logger:** `logging.getLogger("recognizer")` at INFO for all activity lines.
- **No change** to recognition classification, the detect-me pipeline, object-detection behavior, telemetry envelopes, the collector, or the frontend.
- **Test commands:** backend `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`; frontend unaffected (`npm test` should stay green but nothing changes there).

---

### Task 1: `summarize_detections` + capture-loop recognition & detection logging

**Files:**
- Modify: `src/common/object_detector.py`, `src/recognizer/capture_loop.py`
- Test: `tests/test_object_detector.py`, `tests/test_capture_loop_activity_log.py` (new)

**Interfaces:**
- Produces: `summarize_detections(boxes: list) -> str`; per-frame recognition log + per-cycle detection log in `_consume`.

- [ ] **Step 1: Write the failing `summarize_detections` tests**

Add to `tests/test_object_detector.py` (it already imports from `common.object_detector`):

```python
def test_summarize_detections_empty():
    from common.object_detector import summarize_detections
    assert summarize_detections([]) == "none"


def test_summarize_detections_counts_and_orders():
    from common.object_detector import summarize_detections
    boxes = [
        {"bbox": [0, 0, 0, 0], "label": "person", "confidence": 0.9},
        {"bbox": [0, 0, 0, 0], "label": "bus", "confidence": 0.8},
        {"bbox": [0, 0, 0, 0], "label": "person", "confidence": 0.7},
    ]
    assert summarize_detections(boxes) == "2× person, 1× bus"


def test_summarize_detections_single():
    from common.object_detector import summarize_detections
    assert summarize_detections([{"bbox": [0, 0, 0, 0], "label": "cup", "confidence": 0.5}]) == "1× cup"
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_object_detector.py -q`
Expected: FAIL — `summarize_detections` does not exist.

- [ ] **Step 3: Implement `summarize_detections`**

In `src/common/object_detector.py`, add `Counter` to the imports (the module imports `os`, `numpy`, `typing` — add the stdlib line near the top):

```python
from collections import Counter
```

Add the helper (place it after the `COCO_CLASSES`/`Detection` definitions, before `FakeObjectDetector` or near the other module-level helpers):

```python
def summarize_detections(boxes) -> str:
    """Aggregate a detection list into a compact label summary, e.g.
    ``"2× person, 1× bus"`` (counts, ordered by count desc then label asc);
    ``"none"`` for an empty list."""
    if not boxes:
        return "none"
    counts = Counter(b["label"] for b in boxes)
    parts = [f"{n}× {label}" for label, n in
             sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return ", ".join(parts)
```

- [ ] **Step 4: Run the detector tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_object_detector.py -q`
Expected: PASS.

- [ ] **Step 5: Write the failing capture-loop activity-log tests**

Create `tests/test_capture_loop_activity_log.py`:

```python
import logging

import numpy as np

from common.frames import ArrayFrameSource
from common.matching import Prediction
from common.object_detector import FakeObjectDetector
from recognizer.capture_loop import CaptureLoop

FRAME = np.zeros((4, 4, 3), np.uint8)


class _Rec:
    description = None

    def __init__(self, pred):
        self._pred = pred

    def process_frame(self, frame):
        return self._pred


def _silence_telemetry(monkeypatch):
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", lambda p: None)
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_frame",
                        lambda jpeg, boxes=None: None)
    monkeypatch.setattr("recognizer.capture_loop.encode_thumbnail", lambda f: "thumb")


def test_recognition_logs_me(monkeypatch, caplog):
    _silence_telemetry(monkeypatch)
    loop = CaptureLoop(_Rec(Prediction(is_me=True, distance=0.18, confidence=0.82, has_face=True)),
                       ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=True)
    with caplog.at_level(logging.INFO, logger="recognizer"):
        loop._consume()
    assert "me ✓ conf=0.82 dist=0.18" in caplog.messages


def test_recognition_logs_not_me_and_no_face(monkeypatch, caplog):
    _silence_telemetry(monkeypatch)
    for pred, expected in [
        (Prediction(is_me=False, distance=0.55, confidence=0.45, has_face=True), "not-me dist=0.55"),
        (Prediction(is_me=False, distance=1.0, confidence=0.0, has_face=False), "no face"),
    ]:
        caplog.clear()
        loop = CaptureLoop(_Rec(pred), ArrayFrameSource([FRAME]), fps=0,
                           capture_enabled=True, recognize_enabled=True)
        with caplog.at_level(logging.INFO, logger="recognizer"):
            loop._consume()
        assert expected in caplog.messages


def test_detection_logs_summary(monkeypatch, caplog):
    _silence_telemetry(monkeypatch)
    boxes = [
        {"bbox": [0.1, 0.1, 0.2, 0.2], "label": "person", "confidence": 0.9},
        {"bbox": [0.3, 0.3, 0.4, 0.4], "label": "person", "confidence": 0.8},
        {"bbox": [0.5, 0.5, 0.6, 0.6], "label": "bus", "confidence": 0.7},
    ]
    loop = CaptureLoop(_Rec(Prediction(is_me=False, distance=0.9, confidence=0.1, has_face=False)),
                       ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False,
                       detector=FakeObjectDetector(boxes), detect_enabled=True)
    with caplog.at_level(logging.INFO, logger="recognizer"):
        loop._consume()
    assert "objects: 2× person, 1× bus" in caplog.messages


def test_no_activity_logs_when_flags_off(monkeypatch, caplog):
    _silence_telemetry(monkeypatch)
    loop = CaptureLoop(_Rec(Prediction(is_me=False, distance=0.9, confidence=0.1, has_face=False)),
                       ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False, detect_enabled=False)
    with caplog.at_level(logging.INFO, logger="recognizer"):
        loop._consume()
    activity = [m for m in caplog.messages
                if m.startswith(("me ", "not-me", "no face", "objects:"))]
    assert activity == []
```

- [ ] **Step 6: Run to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_capture_loop_activity_log.py -q`
Expected: FAIL — no activity logs are emitted yet.

- [ ] **Step 7: Add the log lines to `_consume`**

In `src/recognizer/capture_loop.py`, add the import (with the other `recognizer`/`common` imports):

```python
from common.object_detector import summarize_detections
```

In `_consume`, extend the detect branch of the thumbnail block to log the summary (the `_log` module logger already exists):

```python
            if self._thumb.due():
                try:
                    boxes = None
                    if self.detect_enabled and self.detector is not None:
                        boxes = self.detector.detect(frame)
                        _log.info("objects: %s", summarize_detections(boxes))
                    telemetry.push_frame(encode_thumbnail(frame), boxes)
                except Exception:
                    pass  # skip a bad frame; never break the loop
```

In the `recognize_enabled` block, add the recognition log right after `telemetry.push_event(pred)`:

```python
            if self.recognize_enabled:
                pred = self.recognizer.process_frame(frame)
                telemetry.push_event(pred)
                if pred.has_face and pred.is_me:
                    _log.info("me ✓ conf=%.2f dist=%.2f", pred.confidence, pred.distance)
                elif pred.has_face:
                    _log.info("not-me dist=%.2f", pred.distance)
                else:
                    _log.info("no face")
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

(Only the three-line recognition log block and the one detection log line are added; every other line in `_consume` is unchanged.)

- [ ] **Step 8: Run the activity-log + existing loop tests**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_capture_loop_activity_log.py tests/test_capture_loop_detect.py tests/test_capture_loop_toggles.py tests/test_capture_loop_gallery.py tests/test_capture_loop_telemetry.py -q`
Expected: PASS — new activity-log tests plus the existing loop tests (they patch `push_event`/`push_frame` and don't assert on logs, so the added INFO lines don't affect them).

- [ ] **Step 9: Run the full backend suite**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`
Expected: PASS, no regressions.

- [ ] **Step 10: Commit**

```bash
git add src/common/object_detector.py src/recognizer/capture_loop.py \
        tests/test_object_detector.py tests/test_capture_loop_activity_log.py
git commit -m "feat(recognizer): verbose recognition + object-detection activity logs"
```

---

### Task 2: Describe-trigger caption logging

**Files:**
- Modify: `src/recognizer/describe_trigger.py`
- Test: `tests/test_describe_trigger.py`

**Interfaces:**
- Produces: an INFO `describe: <caption>` log on a successful describe; a `warning` on failure (replacing the `print`).

- [ ] **Step 1: Write the failing describe-log tests**

Add to `tests/test_describe_trigger.py` (it already has `FakeClient`, `InlineExecutor`, `FakeClock`, `_me()`, and a `_trigger(client, clock)` helper). Add:

```python
import logging


class _RaisingClient:
    def describe(self, frame):
        raise RuntimeError("vlm down")


def test_describe_success_logs_caption(caplog):
    trig = DescribeTrigger(FakeClient("a person at a desk"), on_result=lambda t: None,
                           interval=10.0, clock=FakeClock(), executor=InlineExecutor())
    with caplog.at_level(logging.INFO, logger="recognizer"):
        trig.maybe_trigger(np.zeros((4, 4, 3), np.uint8), _me())
    assert "describe: a person at a desk" in caplog.messages


def test_describe_failure_logs_warning(caplog):
    trig = DescribeTrigger(_RaisingClient(), on_result=lambda t: None,
                           interval=10.0, clock=FakeClock(), executor=InlineExecutor())
    with caplog.at_level(logging.WARNING, logger="recognizer"):
        trig.maybe_trigger(np.zeros((4, 4, 3), np.uint8), _me())  # must not raise
    assert any("describe failed" in m for m in caplog.messages)
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_describe_trigger.py -q`
Expected: FAIL — the success path logs nothing and the failure path uses `print`, not the `recognizer` logger.

- [ ] **Step 3: Add logging to the describe trigger**

In `src/recognizer/describe_trigger.py`, add the imports/logger at the top (after `import threading`):

```python
import logging
```

and a module logger (near the top, after the imports):

```python
_log = logging.getLogger("recognizer")
```

Change `_run` to log the caption on success and warn on failure:

```python
    def _run(self, frame: np.ndarray) -> None:
        try:
            text = self.client.describe(frame)
            if text:
                self.on_result(text)
                _log.info("describe: %s", text)
        except Exception as exc:  # never let a describe failure kill the loop
            _log.warning("describe failed: %s", exc)
        finally:
            with self._lock:
                self._in_flight = False
```

- [ ] **Step 4: Run the describe-trigger tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_describe_trigger.py -q`
Expected: PASS (existing debounce/trigger tests + the two new logging tests).

- [ ] **Step 5: Run the full backend suite**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`
Expected: PASS, no regressions.

- [ ] **Step 6: Commit**

```bash
git add src/recognizer/describe_trigger.py tests/test_describe_trigger.py
git commit -m "feat(recognizer): log describe captions (and warn on failure)"
```

---

## Self-Review notes

- **Spec coverage:**
  - `summarize_detections` (empty → "none", counts + ordering) → Task 1.
  - Per-frame recognition logs (me/not-me/no-face, exact formats) → Task 1 `_consume`.
  - Per-cycle `objects: …` detection log → Task 1 `_consume` detect branch.
  - Describe caption INFO log + failure warning (replacing `print`) → Task 2.
  - "No activity logs when flags off" + existing pipelines unchanged → Task 1 test + the fact that only log lines are added.
  - Acceptance 1–5 → Task 1 (recognition + detection), Task 2 (describe); both suites via each task's runs.
- **Placeholder scan:** none — every step has concrete code and commands.
- **Type/string consistency:** the recognition formats (`me ✓ conf=%.2f dist=%.2f`, `not-me dist=%.2f`, `no face`) and the `objects: %s` / `describe: %s` templates match the tests' expected strings exactly; `summarize_detections` output (`"2× person, 1× bus"`, `"none"`) matches the detection-log test and the helper tests. All logs use `logging.getLogger("recognizer")` so `caplog`'s `logger="recognizer"` captures them and the telemetry handler tags them `source: "recognizer"`. The `×` character is the U+00D7 multiplication sign in both the helper and its tests.
