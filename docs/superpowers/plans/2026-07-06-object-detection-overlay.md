# Object Detection Overlay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an independent "Object detection" switch (next to AI Recognizer) that overlays green YOLOv8n boxes on the Live camera feed, without touching the existing face "detect-me" pipeline.

**Architecture:** A new `ObjectDetector` (YOLOv8n ONNX via the existing onnxruntime) runs in the recognizer's capture loop behind a `detect` flag, only on the ~1 s-throttled thumbnail frames. Boxes ride the `frame` telemetry payload and render as scaled green rectangles over the CameraPane `<img>`. A third toggle flips the flag through the existing `/control` proxy; `/health` surfaces it.

**Tech Stack:** onnxruntime + numpy + cv2 (all already present); FastAPI; React 19 + TypeScript; Vitest + RTL.

## Global Constraints

- **Detect-me is untouched.** No change to the embedder, `predict`, events, gallery, metrics, the Pipeline tab, or the capture/recognize toggles' behavior. This feature is purely additive.
- **`Detection` shape (exact):** `{"bbox": [x1, y1, x2, y2], "label": str, "confidence": float}`, bbox **normalized 0–1** of frame width/height.
- **Detector params:** confidence threshold **0.35**, NMS IoU **0.45**, input size **640**, cap **20** boxes (highest-confidence first). COCO-80 labels.
- **`detect` flag** is independent of `recognize`; both require `capture` on. `DETECT_AUTOSTART` env default **False**.
- **Boxes ride the frame:** `frame_envelope(..., boxes=None)` includes `"boxes"` only when non-empty (backward-compatible — absent when off). Detection runs only when `detect` on, only on throttled thumbnail frames.
- **Model:** `yolov8n.onnx` under `MODELS_DIR` (default `models/`), fetched by `make fetch-yolo`; a missing model → `detect()` returns `[]` + one log line (no crash).
- **Overlay:** green rectangles + `label conf%` on the Live tab CameraPane, scaled from normalized coords.
- **Test commands:** backend `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`; frontend `npm test` / `npx vitest run <path>` and `npm run build` from `src/web/frontend/`.

---

### Task 1: `ObjectDetector` module + model fetch

**Files:**
- Create: `src/common/object_detector.py`, `scripts/fetch_yolo.py`
- Modify: `Makefile` (add `fetch-yolo` target)
- Test: `tests/test_object_detector.py` (new)

**Interfaces:**
- Produces: `Detection` (dict), `ObjectDetector` Protocol, `FakeObjectDetector(detections)`, `YoloObjectDetector(model_path, conf=0.35, iou=0.45, max_det=20, input_size=640, session=None)` with `detect(frame) -> list[Detection]`; pure helpers `letterbox_params`, `postprocess`.

- [ ] **Step 1: Write the failing detector tests**

Create `tests/test_object_detector.py`:

```python
import numpy as np
import pytest

from common.object_detector import (
    COCO_CLASSES, FakeObjectDetector, YoloObjectDetector,
    letterbox_params, postprocess,
)


def _output_with_box(cx, cy, w, h, cls, score, n_anchors=8400):
    out = np.zeros((1, 84, n_anchors), dtype=np.float32)
    out[0, 0, 0], out[0, 1, 0], out[0, 2, 0], out[0, 3, 0] = cx, cy, w, h
    out[0, 4 + cls, 0] = score
    return out


def test_letterbox_params_scales_and_pads():
    scale, pad_x, pad_y, nw, nh = letterbox_params(1280, 720, 640)
    assert scale == 0.5
    assert (nw, nh) == (640, 360)
    assert pad_x == 0.0 and pad_y == 140.0


def test_fake_detector_returns_fixed_list():
    d = [{"bbox": [0.1, 0.1, 0.2, 0.2], "label": "cup", "confidence": 0.7}]
    assert FakeObjectDetector(d).detect(np.zeros((4, 4, 3), np.uint8)) == d


def test_postprocess_decodes_one_box_normalized():
    out = _output_with_box(320, 320, 100, 100, cls=0, score=0.9)  # person, centered
    dets = postprocess(out, scale=1.0, pad_x=0.0, pad_y=0.0, w=640, h=640,
                       conf_thr=0.35, iou_thr=0.45, max_det=20)
    assert len(dets) == 1
    assert dets[0]["label"] == "person"
    assert dets[0]["confidence"] == pytest.approx(0.9)
    x1, y1, x2, y2 = dets[0]["bbox"]
    assert x1 == pytest.approx(270 / 640) and y2 == pytest.approx(370 / 640)


def test_postprocess_drops_below_threshold():
    out = _output_with_box(320, 320, 100, 100, cls=0, score=0.2)
    assert postprocess(out, 1.0, 0.0, 0.0, 640, 640, 0.35, 0.45, 20) == []


def test_postprocess_nms_dedupes_overlapping():
    out = _output_with_box(320, 320, 100, 100, cls=0, score=0.9)
    out[0, 0, 1], out[0, 1, 1], out[0, 2, 1], out[0, 3, 1] = 322, 321, 100, 100  # near-identical
    out[0, 4, 1] = 0.8
    dets = postprocess(out, 1.0, 0.0, 0.0, 640, 640, 0.35, 0.45, 20)
    assert len(dets) == 1  # the lower-scoring duplicate is suppressed


def test_postprocess_caps_at_max_det():
    out = np.zeros((1, 84, 8400), np.float32)
    for i in range(25):  # 25 well-separated person boxes
        out[0, 0, i], out[0, 1, i] = 20 + i * 20, 20 + i * 20
        out[0, 2, i], out[0, 3, i] = 10, 10
        out[0, 4, i] = 0.9
    dets = postprocess(out, 1.0, 0.0, 0.0, 640, 640, 0.35, 0.45, max_det=20)
    assert len(dets) == 20


class _FakeSession:
    def __init__(self, output):
        self._output = output

    def get_inputs(self):
        class _I:
            name = "images"
        return [_I()]

    def run(self, _out_names, _feeds):
        return [self._output]


def test_detect_with_injected_session():
    pytest.importorskip("cv2")
    frame = np.zeros((640, 640, 3), np.uint8)
    out = _output_with_box(320, 320, 100, 100, cls=0, score=0.9)
    det = YoloObjectDetector("unused.onnx", session=_FakeSession(out))
    result = det.detect(frame)
    assert len(result) == 1 and result[0]["label"] == "person"


def test_detect_missing_model_returns_empty(tmp_path):
    det = YoloObjectDetector(str(tmp_path / "nope.onnx"))  # no session, no file
    assert det.detect(np.zeros((640, 640, 3), np.uint8)) == []


def test_coco_has_80_classes():
    assert len(COCO_CLASSES) == 80 and COCO_CLASSES[0] == "person"
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_object_detector.py -q`
Expected: FAIL — `common.object_detector` does not exist.

- [ ] **Step 3: Implement the detector module**

Create `src/common/object_detector.py`:

```python
"""General object detector (YOLOv8n, ONNX/CPU) — mirrors the Embedder abstraction.

Turns a frame into a list of detections (bbox normalized 0..1, label, confidence).
The InsightFace face pipeline is untouched; this is an independent, optional model
behind the dashboard's Object-detection switch. Kept small so a fake stands in for
tests and the ONNX model only loads in production.
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional, Protocol, TypedDict

import numpy as np

_log = logging.getLogger("recognizer")

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


class Detection(TypedDict):
    bbox: list  # [x1, y1, x2, y2], normalized 0..1 of frame width/height
    label: str
    confidence: float


class ObjectDetector(Protocol):
    def detect(self, frame: np.ndarray) -> List[Detection]:
        ...


class FakeObjectDetector:
    """Returns a fixed detection list; for loop/integration tests."""

    def __init__(self, detections: Optional[List[Detection]] = None):
        self._detections = list(detections or [])

    def detect(self, frame: np.ndarray) -> List[Detection]:
        return list(self._detections)


def letterbox_params(w: int, h: int, size: int):
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x = (size - nw) / 2.0
    pad_y = (size - nh) / 2.0
    return scale, pad_x, pad_y, nw, nh


def _letterbox(frame: np.ndarray, size: int):
    import cv2

    h, w = frame.shape[:2]
    scale, pad_x, pad_y, nw, nh = letterbox_params(w, h, size)
    resized = cv2.resize(frame, (nw, nh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = int(round(pad_y)), int(round(pad_x))
    canvas[top:top + nh, left:left + nw] = resized
    blob = canvas[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
    blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0
    return blob[None], scale, pad_x, pad_y


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list:
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        ious = _iou(boxes[i], boxes[rest])
        order = rest[ious <= iou_thr]
    return keep


def postprocess(output: np.ndarray, scale: float, pad_x: float, pad_y: float,
                w: int, h: int, conf_thr: float, iou_thr: float,
                max_det: int) -> List[Detection]:
    pred = np.squeeze(output, 0).T          # (anchors, 84)
    boxes_cxcywh = pred[:, :4]
    scores_all = pred[:, 4:]                # (anchors, 80)
    class_ids = scores_all.argmax(1)
    confs = scores_all.max(1)
    mask = confs >= conf_thr
    if not mask.any():
        return []
    boxes_cxcywh, class_ids, confs = boxes_cxcywh[mask], class_ids[mask], confs[mask]
    cx, cy, bw, bh = boxes_cxcywh.T
    x1 = (cx - bw / 2 - pad_x) / scale
    y1 = (cy - bh / 2 - pad_y) / scale
    x2 = (cx + bw / 2 - pad_x) / scale
    y2 = (cy + bh / 2 - pad_y) / scale
    xyxy = np.stack([x1, y1, x2, y2], axis=1)
    keep = _nms(xyxy, confs, iou_thr)[:max_det]
    dets: List[Detection] = []
    for i in keep:
        bx1, by1, bx2, by2 = xyxy[i]
        dets.append(Detection(
            bbox=[float(np.clip(bx1 / w, 0.0, 1.0)), float(np.clip(by1 / h, 0.0, 1.0)),
                  float(np.clip(bx2 / w, 0.0, 1.0)), float(np.clip(by2 / h, 0.0, 1.0))],
            label=COCO_CLASSES[int(class_ids[i])],
            confidence=float(confs[i]),
        ))
    return dets


class YoloObjectDetector:
    """YOLOv8n ONNX detector (CPU). Model loads lazily; a missing file disables it."""

    def __init__(self, model_path, conf: float = 0.35, iou: float = 0.45,
                 max_det: int = 20, input_size: int = 640, session=None):
        self.model_path = str(model_path)
        self.conf = conf
        self.iou = iou
        self.max_det = max_det
        self.input_size = input_size
        self._session = session
        self._load_failed = False

    def _ensure(self):
        if self._session is not None:
            return self._session
        if self._load_failed:
            return None
        if not os.path.exists(self.model_path):
            _log.warning("object-detection model missing at %s; overlay disabled",
                         self.model_path)
            self._load_failed = True
            return None
        import onnxruntime as ort

        self._session = ort.InferenceSession(
            self.model_path, providers=["CPUExecutionProvider"])
        return self._session

    def detect(self, frame: np.ndarray) -> List[Detection]:
        sess = self._ensure()
        if sess is None:
            return []
        try:
            h, w = frame.shape[:2]
            blob, scale, pad_x, pad_y = _letterbox(frame, self.input_size)
            name = sess.get_inputs()[0].name
            out = sess.run(None, {name: blob})[0]
            return postprocess(out, scale, pad_x, pad_y, w, h,
                               self.conf, self.iou, self.max_det)
        except Exception:
            _log.warning("object detection failed", exc_info=True)
            return []
```

- [ ] **Step 4: Run the detector tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_object_detector.py -q`
Expected: PASS (the `test_detect_with_injected_session` runs if cv2 is importable, else skips; all others pass).

- [ ] **Step 5: Add the model-fetch script + Make target**

Create `scripts/fetch_yolo.py`:

```python
"""Download yolov8n.onnx into MODELS_DIR (idempotent, cached like buffalo_l).

Pinned source: a pre-exported yolov8n.onnx hosted on Hugging Face. Override the URL
with YOLO_ONNX_URL if the pin moves. Manual fallback (no torch in this repo):
    pip install ultralytics && yolo export model=yolov8n.pt format=onnx opset=12
    mv yolov8n.onnx "$MODELS_DIR/yolov8n.onnx"
"""
from __future__ import annotations

import os
import sys
import urllib.request

URL = os.environ.get(
    "YOLO_ONNX_URL",
    "https://huggingface.co/onnx-community/yolov8n/resolve/main/onnx/model.onnx",
)


def main() -> int:
    models_dir = os.environ.get("MODELS_DIR", "models")
    os.makedirs(models_dir, exist_ok=True)
    dest = os.path.join(models_dir, "yolov8n.onnx")
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"[=] {dest} already present")
        return 0
    print(f"[*] downloading {URL} -> {dest}")
    try:
        urllib.request.urlretrieve(URL, dest)
    except Exception as exc:  # noqa: BLE001
        print(f"[!] download failed: {exc}\n    Set YOLO_ONNX_URL or use the manual "
              f"export in this script's docstring.", file=sys.stderr)
        return 1
    print(f"[=] wrote {dest} ({os.path.getsize(dest)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

In `Makefile`, add a target (place near the other model/setup targets):

```makefile
fetch-yolo:
	@mkdir -p ./models
	python scripts/fetch_yolo.py
```

Note: the pinned URL must resolve to a standard YOLOv8n ONNX graph with a single image input `(1,3,640,640)` and output `(1,84,8400)`. Confirm with a `HEAD`/small download; the detector tests do not depend on the download (they use a fake session / pure post-processing), so a failed fetch does not block the suite. If the pinned repo differs, set `YOLO_ONNX_URL` or use the docstring's export fallback.

- [ ] **Step 6: Commit**

```bash
git add src/common/object_detector.py scripts/fetch_yolo.py Makefile \
        tests/test_object_detector.py
git commit -m "feat: YOLOv8n object detector module + model fetch"
```

---

### Task 2: Recognizer integration (telemetry boxes, capture-loop flag, control/config)

**Files:**
- Modify: `src/common/telemetry.py`, `src/recognizer/capture_loop.py`, `src/common/config.py`, `src/recognizer/app.py`
- Test: `tests/test_telemetry.py`, `tests/test_capture_loop_detect.py` (new), `tests/test_config.py`, `tests/test_recognizer_app.py` (the recognizer `/control`+`/status` tests live here)

**Interfaces:**
- Consumes: `ObjectDetector`/`YoloObjectDetector`/`FakeObjectDetector` (Task 1).
- Produces: `frame_envelope(..., boxes=None)` / `push_frame(jpeg, boxes=None)`; `CaptureLoop(..., detector=None, detect_enabled=False)`; `config.detect_autostart`; recognizer `/control {detect}` + `/status.detect`.

- [ ] **Step 1: Write the failing telemetry test**

Add to `tests/test_telemetry.py`:

```python
def test_frame_envelope_includes_boxes_only_when_present():
    from common.telemetry import frame_envelope
    plain = frame_envelope("recognizer", "AABB", ts=1.0)
    assert plain == {"type": "frame", "ts": 1.0, "source": "recognizer", "jpeg_b64": "AABB"}
    boxed = frame_envelope("recognizer", "AABB", ts=1.0,
                           boxes=[{"bbox": [0.1, 0.1, 0.2, 0.2], "label": "cup", "confidence": 0.7}])
    assert boxed["boxes"] == [{"bbox": [0.1, 0.1, 0.2, 0.2], "label": "cup", "confidence": 0.7}]
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_telemetry.py -q`
Expected: FAIL — `frame_envelope` takes no `boxes`.

- [ ] **Step 3: Add `boxes` to the frame telemetry**

In `src/common/telemetry.py`, replace `frame_envelope` and `push_frame`:

```python
def frame_envelope(source: str, jpeg_b64: str, ts: float, boxes=None) -> dict:
    env = {"type": "frame", "ts": ts, "source": source, "jpeg_b64": jpeg_b64}
    if boxes:
        env["boxes"] = boxes
    return env
```

```python
def push_frame(jpeg_b64: str, boxes=None) -> None:
    if _client is None:
        return
    _client.send(frame_envelope(_source, jpeg_b64, _clock(), boxes))
```

- [ ] **Step 4: Run the telemetry tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_telemetry.py -q`
Expected: PASS (existing frame tests still pass — no `boxes` → identical envelope).

- [ ] **Step 5: Write the failing capture-loop detect test**

Create `tests/test_capture_loop_detect.py`:

```python
import numpy as np

from common.frames import ArrayFrameSource
from common.matching import Prediction
from common.object_detector import FakeObjectDetector
from recognizer.capture_loop import CaptureLoop

FRAME = np.zeros((4, 4, 3), np.uint8)
BOXES = [{"bbox": [0.1, 0.1, 0.2, 0.2], "label": "cup", "confidence": 0.7}]


class _Rec:
    description = None

    def process_frame(self, frame):
        return Prediction(is_me=False, distance=0.9, confidence=0.1, has_face=False)


def _patch(monkeypatch):
    frames = []
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_event", lambda p: None)
    monkeypatch.setattr("recognizer.capture_loop.encode_thumbnail", lambda f: "thumb")
    monkeypatch.setattr("recognizer.capture_loop.telemetry.push_frame",
                        lambda jpeg, boxes=None: frames.append((jpeg, boxes)))
    return frames


def test_detect_on_pushes_frame_with_boxes(monkeypatch):
    frames = _patch(monkeypatch)
    loop = CaptureLoop(_Rec(), ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False,
                       detector=FakeObjectDetector(BOXES), detect_enabled=True)
    loop._consume()
    assert frames == [("thumb", BOXES)]


def test_detect_off_pushes_frame_without_boxes(monkeypatch):
    frames = _patch(monkeypatch)
    called = []
    detector = FakeObjectDetector(BOXES)
    orig = detector.detect
    detector.detect = lambda f: (called.append(1), orig(f))[1]
    loop = CaptureLoop(_Rec(), ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False,
                       detector=detector, detect_enabled=False)
    loop._consume()
    assert frames == [("thumb", None)]
    assert called == []            # detector not invoked when detect is off


def test_detector_error_never_breaks_the_loop(monkeypatch):
    frames = _patch(monkeypatch)

    class _Boom:
        def detect(self, frame):
            raise RuntimeError("bad frame")

    loop = CaptureLoop(_Rec(), ArrayFrameSource([FRAME]), fps=0,
                       capture_enabled=True, recognize_enabled=False,
                       detector=_Boom(), detect_enabled=True)
    loop._consume()  # must not raise; frame push is skipped by the try/except
```

- [ ] **Step 6: Run to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_capture_loop_detect.py -q`
Expected: FAIL — `CaptureLoop` takes no `detector`/`detect_enabled`.

- [ ] **Step 7: Add the detect flag + detector to the loop**

In `src/recognizer/capture_loop.py`, extend `__init__` (add params + attrs after the existing `recognize_enabled` handling):

```python
    def __init__(self, recognizer: Recognizer, source: FrameSource, fps: float = 2.0,
                 trigger=None, reconnect: bool = False,
                 backoff=(1.0, 2.0, 5.0, 10.0),
                 capture_enabled: bool = True, recognize_enabled: bool = True,
                 detector=None, detect_enabled: bool = False):
```

and, next to the other flags:

```python
        self.capture_enabled = capture_enabled
        self.recognize_enabled = recognize_enabled
        self.detector = detector
        self.detect_enabled = detect_enabled
```

In `_consume`, replace the thumbnail-push block:

```python
            if self._thumb.due():
                try:
                    boxes = None
                    if self.detect_enabled and self.detector is not None:
                        boxes = self.detector.detect(frame)
                    telemetry.push_frame(encode_thumbnail(frame), boxes)
                except Exception:
                    pass  # skip a bad frame; never break the loop
```

- [ ] **Step 8: Run the loop tests to verify they pass**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_capture_loop_detect.py tests/test_capture_loop_toggles.py tests/test_capture_loop_gallery.py tests/test_capture_loop_telemetry.py -q`
Expected: PASS (new detect tests + existing loop tests — the latter construct the loop without a detector, so `detect_enabled` defaults False and behavior is unchanged).

- [ ] **Step 9: Write the failing config test**

Add to `tests/test_config.py` (it uses `importlib.reload`; follow the existing pattern in that file for env-var cases):

```python
def test_detect_autostart_defaults_false_and_reads_env(monkeypatch):
    import importlib
    import common.config as config
    monkeypatch.delenv("DETECT_AUTOSTART", raising=False)
    importlib.reload(config)
    assert config.Config().detect_autostart is False
    monkeypatch.setenv("DETECT_AUTOSTART", "1")
    importlib.reload(config)
    assert config.Config().detect_autostart is True
    monkeypatch.delenv("DETECT_AUTOSTART", raising=False)
    importlib.reload(config)
```

- [ ] **Step 10: Run to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_config.py -q`
Expected: FAIL — `Config` has no `detect_autostart`.

- [ ] **Step 11: Add the config flag**

In `src/common/config.py`, after `recognize_autostart`:

```python
    detect_autostart: bool = _bool("DETECT_AUTOSTART", False)
```

- [ ] **Step 12: Wire the detector + `detect` control into the recognizer app**

In `src/recognizer/app.py`:

Add the import (with the other `common`/`recognizer` imports):

```python
from common.object_detector import YoloObjectDetector
```

Build a detector and pass it to the loop. Replace the `loop = CaptureLoop(...)` construction with:

```python
    from pathlib import Path as _Path
    detector = YoloObjectDetector(_Path(config.models_dir) / "yolov8n.onnx")
    loop = CaptureLoop(recognizer, source, fps=config.fps, trigger=trigger,
                       reconnect=True,
                       capture_enabled=config.capture_autostart,
                       recognize_enabled=config.recognize_autostart,
                       detector=detector,
                       detect_enabled=config.detect_autostart)
```

(`Path` is already imported at module top; the local alias avoids assuming — if `Path` is already imported, use it directly instead of the alias.)

Extend `_control_state` to report `detect`:

```python
    def _control_state() -> dict:
        lp = app.state.loop
        if lp is None:
            return {"capture": False, "recognize": False, "detect": False}
        return {"capture": lp.capture_enabled, "recognize": lp.recognize_enabled,
                "detect": lp.detect_enabled}
```

Extend `POST /control` to apply `detect`:

```python
    @app.post("/control")
    def control(patch: dict) -> dict:
        lp = app.state.loop
        if lp is not None:
            if "capture" in patch:
                lp.capture_enabled = bool(patch["capture"])
            if "recognize" in patch:
                lp.recognize_enabled = bool(patch["recognize"])
            if "detect" in patch:
                lp.detect_enabled = bool(patch["detect"])
        return _control_state()
```

- [ ] **Step 13: Update the recognizer control test**

In `tests/test_recognizer_app.py` (the recognizer `/control`+`/status` tests live here), add a case asserting `detect` round-trips, mirroring the existing capture/recognize case, e.g.:

```python
def test_control_toggles_detect(client):
    assert client.post("/control", json={"detect": True}).json()["detect"] is True
    assert client.get("/status").json()["detect"] is True
    assert client.post("/control", json={"detect": False}).json()["detect"] is False
```

(Adapt the fixture/client name and the existing dict-equality expectations in that file to include the new `detect` key — the `_control_state` dict now has three keys. If an existing test strict-compares the control dict, add `"detect": False` to its expected value.)

- [ ] **Step 14: Run the full backend suite**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest -q`
Expected: PASS, no regressions.

- [ ] **Step 15: Commit**

```bash
git add src/common/telemetry.py src/recognizer/capture_loop.py src/common/config.py \
        src/recognizer/app.py tests/test_telemetry.py tests/test_capture_loop_detect.py \
        tests/test_config.py tests/test_recognizer_app.py
git commit -m "feat(recognizer): object-detection capture-loop flag + frame boxes + /control detect"
```

---

### Task 3: Web `/health` + frontend types + the third toggle

**Files:**
- Modify: `src/web/health.py`, `src/web/frontend/src/health.ts`, `src/web/frontend/src/types.ts`, `src/web/frontend/src/components/ControlToggles.tsx`
- Test: `tests/test_health.py`, `src/web/frontend/src/components/__tests__/controltoggles.test.tsx`

**Interfaces:**
- Consumes: recognizer `/status.detect` (Task 2).
- Produces: `/health` recognizer entry has `detect`; `ServiceHealth.detect?`; `DetectionBox` type + `FrameItem.boxes?`; a third "Object detection" toggle posting `{detect}`.

- [ ] **Step 1: Update the failing health test**

In `tests/test_health.py`, `test_all_services_up`: add `"detect": False` to the expected recognizer dict (the `/status` fake stays `{"ready": True}`, so capture/recognize/detect all default False):

```python
    assert svc["recognizer"] == {"name": "recognizer", "up": True, "ready": True,
                                 "capture": False, "recognize": False, "detect": False,
                                 "frames_processed": 5, "me_detections": 2,
                                 "threshold": 0.35}
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_health.py::test_all_services_up -q`
Expected: FAIL — the recognizer entry has no `detect`.

- [ ] **Step 3: Surface `detect` in `/health`**

In `src/web/health.py`, `_recognizer`, add `detect` next to `capture`/`recognize`:

```python
                "recognize": bool(status.get("recognize", False)),
                "detect": bool(status.get("detect", False)),
```

- [ ] **Step 4: Extend the frontend types**

In `src/web/frontend/src/health.ts`, add `detect?: boolean;` to `ServiceHealth` (after `recognize?`).

In `src/web/frontend/src/types.ts`, add `DetectionBox` and extend `FrameItem`:

```ts
export interface DetectionBox {
  bbox: [number, number, number, number];
  label: string;
  confidence: number;
}

export interface FrameItem {
  type: "frame";
  ts: number;
  source: string;
  jpeg_b64: string;
  boxes?: DetectionBox[];
}
```

- [ ] **Step 5: Write the failing ControlToggles test**

Add to `src/web/frontend/src/components/__tests__/controltoggles.test.tsx`:

```tsx
it("renders an Object detection switch, disabled when capture is off", () => {
  render(<ControlToggles recognizer={{ name: "recognizer", up: true, capture: false }}
                         postControl={vi.fn(async () => ({ capture: false, recognize: false, detect: false }))} />);
  const t = screen.getByRole("button", { name: "Object detection" });
  expect(t).toBeDisabled();
});

it("posts {detect} when the Object detection switch is clicked", async () => {
  const postControl = vi.fn(async () => ({ capture: true, recognize: false, detect: true }));
  render(<ControlToggles recognizer={{ name: "recognizer", up: true, capture: true, detect: false }}
                         postControl={postControl} />);
  screen.getByRole("button", { name: "Object detection" }).click();
  expect(postControl).toHaveBeenCalledWith({ detect: true });
});
```

(If the existing test file imports differ, match its existing `render`/`vi` setup.)

- [ ] **Step 6: Run to verify it fails**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/controltoggles.test.tsx`
Expected: FAIL — there is no Object detection toggle.

- [ ] **Step 7: Add the third toggle**

In `src/web/frontend/src/components/ControlToggles.tsx`:

Extend `ControlState`:

```ts
export interface ControlState {
  capture: boolean;
  recognize: boolean;
  detect: boolean;
}
```

Add the `detect` health read + optimistic field (mirroring `recognize`):

```ts
  const healthDetect = !!recognizer?.detect;
```

```ts
  const detect = pending.detect ?? healthDetect;
```

In the reconcile `useEffect`, clear `detect` when health catches up (add alongside the capture/recognize lines):

```ts
      if (p.detect !== undefined && healthDetect === p.detect) delete next.detect;
```

and add `healthDetect` to that effect's dependency array.

Render the third toggle after the AI Recognizer one (disabled when capture is off, same as recognize):

```tsx
      <Toggle label="Object detection" on={detect} disabled={!up || !capture}
              onClick={() => toggle({ detect: !detect })} />
```

- [ ] **Step 8: Run the ControlToggles tests to verify they pass**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/controltoggles.test.tsx`
Expected: PASS (existing toggle tests + the two new ones).

- [ ] **Step 9: Run the backend health test + frontend type-check**

Run: `uv run --with pytest --with httpx --with fastapi --with numpy pytest tests/test_health.py -q`
Run (from `src/web/frontend/`): `npx tsc --noEmit`
Expected: both PASS.

- [ ] **Step 10: Commit**

```bash
git add src/web/health.py src/web/frontend/src/health.ts src/web/frontend/src/types.ts \
        src/web/frontend/src/components/ControlToggles.tsx \
        src/web/frontend/src/components/__tests__/controltoggles.test.tsx tests/test_health.py
git commit -m "feat(web): object-detection toggle + detect in /health + box types"
```

---

### Task 4: CameraPane box overlay

**Files:**
- Modify: `src/web/frontend/src/components/CameraPane.tsx`
- Test: `src/web/frontend/src/components/__tests__/camerapane.test.tsx` (new)

**Interfaces:**
- Consumes: `FrameItem.boxes` (Task 3 types).
- Produces: green box overlay over the camera `<img>`.

- [ ] **Step 1: Write the failing CameraPane test**

Create `src/web/frontend/src/components/__tests__/camerapane.test.tsx`:

```tsx
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { CameraPane } from "../CameraPane";
import type { FrameItem } from "../../types";

function frame(over: Partial<FrameItem> = {}): FrameItem {
  return { type: "frame", ts: 1, source: "recognizer", jpeg_b64: "AAA", ...over };
}

describe("CameraPane overlay", () => {
  it("renders a labeled box per detection", () => {
    const f = frame({ boxes: [
      { bbox: [0.1, 0.1, 0.5, 0.5], label: "person", confidence: 0.82 },
      { bbox: [0.6, 0.6, 0.8, 0.8], label: "cup", confidence: 0.5 },
    ] });
    render(<CameraPane frame={f} latest={null} />);
    expect(screen.getByText(/person/)).toBeInTheDocument();
    expect(screen.getByText(/cup/)).toBeInTheDocument();
    expect(screen.getAllByTestId("detection-box")).toHaveLength(2);
  });

  it("renders no boxes when there are none", () => {
    render(<CameraPane frame={frame()} latest={null} />);
    expect(screen.queryByTestId("detection-box")).toBeNull();
  });
});
```

- [ ] **Step 2: Run to verify it fails**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/camerapane.test.tsx`
Expected: FAIL — no boxes are rendered.

- [ ] **Step 3: Add the overlay to CameraPane**

Replace `src/web/frontend/src/components/CameraPane.tsx` (wrap the `<img>` in a relatively-positioned box and render `frame.boxes`; the existing status view is unchanged):

```tsx
import type { DetectionBox, FrameItem, Prediction } from "../types";
import { Pane } from "./Pane";

function statusView(latest: Prediction | null): { cls: string; text: string } {
  if (!latest) return { cls: "text-[#888]", text: "—" };
  if (!latest.has_face) return { cls: "text-[#888]", text: "no face" };
  if (latest.is_me) return { cls: "text-[#7fdca0]", text: `ME ✓  ${(latest.confidence ?? 0).toFixed(2)}` };
  return { cls: "text-[#e88]", text: "not me" };
}

function boxStyle(b: DetectionBox): React.CSSProperties {
  const [x1, y1, x2, y2] = b.bbox;
  return {
    left: `${x1 * 100}%`,
    top: `${y1 * 100}%`,
    width: `${(x2 - x1) * 100}%`,
    height: `${(y2 - y1) * 100}%`,
  };
}

export function CameraPane({
  frame,
  latest,
}: {
  frame: FrameItem | null;
  latest: Prediction | null;
}) {
  const s = statusView(latest);
  const boxes = frame?.boxes ?? [];
  return (
    <Pane title="Camera">
      <div className="relative w-full">
        <img
          className="w-full bg-black rounded-[4px] block"
          alt="camera"
          src={frame && frame.jpeg_b64 ? `data:image/jpeg;base64,${frame.jpeg_b64}` : undefined}
        />
        {boxes.map((b, i) => (
          <div
            key={i}
            data-testid="detection-box"
            className="absolute border-2 border-[#3f6] rounded-[2px] pointer-events-none"
            style={boxStyle(b)}
          >
            <span className="absolute -top-[15px] left-0 text-[9px] leading-none bg-[#3f6] text-black px-[3px] py-[1px] rounded-[2px] whitespace-nowrap">
              {b.label} {Math.round(b.confidence * 100)}%
            </span>
          </div>
        ))}
      </div>
      <div className={`text-[20px] font-bold px-[10px] py-[8px] text-center ${s.cls}`}>
        {s.text}
      </div>
    </Pane>
  );
}
```

- [ ] **Step 4: Run the CameraPane tests to verify they pass**

Run (from `src/web/frontend/`): `npx vitest run src/components/__tests__/camerapane.test.tsx`
Expected: PASS (2 passed).

- [ ] **Step 5: Run the full frontend suite and build**

Run (from `src/web/frontend/`): `npm test && npm run build`
Expected: all test files pass (the existing App/panes tests still pass — `boxes` is optional and defaults to none); `npm run build` type-checks and bundles.

- [ ] **Step 6: Commit**

```bash
git add src/web/frontend/src/components/CameraPane.tsx \
        src/web/frontend/src/components/__tests__/camerapane.test.tsx
git commit -m "feat(web): green object-detection box overlay on the camera pane"
```

---

## Self-Review notes

- **Spec coverage:**
  - `ObjectDetector` (Protocol + fake + YOLOv8n ONNX, letterbox/decode/NMS/normalize/cap-20, COCO-80, graceful missing-model) + `make fetch-yolo` → Task 1.
  - `frame` telemetry carries `boxes` (only when present); capture-loop `detect_enabled` runs the detector on throttled frames; `config.detect_autostart`; recognizer `/control`+`/status` `detect` → Task 2.
  - `/health` `detect`; `ServiceHealth.detect`; `DetectionBox`/`FrameItem.boxes`; third independent "Object detection" toggle (disabled when capture off) → Task 3.
  - Green box overlay scaled from normalized coords on the Live CameraPane → Task 4.
  - Detect-me untouched: no task modifies the embedder/`predict`/events/gallery/metrics/Pipeline; the loop's recognize branch is unchanged (the detect branch is added only in the thumbnail-push block). Acceptance 1–6 spread across Tasks 1–4; both suites via each task's runs.
- **Placeholder scan:** none — every step has concrete code and commands. The one runtime-only unknown (the pinned model URL) is isolated to `fetch_yolo.py`, off the test path, with a documented override + export fallback.
- **Type consistency:** `Detection`/`DetectionBox` keys (`bbox`, `label`, `confidence`) match across the Python detector (Task 1), the frame telemetry `boxes` (Task 2), the TS `DetectionBox` + `FrameItem.boxes` (Task 3), and `CameraPane`'s `boxStyle`/render (Task 4). `ControlState` gains `detect` (Task 3) matching the recognizer `_control_state` dict (Task 2). `detect_enabled`/`detect` naming is consistent loop→app→health→frontend. The `bbox` is `[number,number,number,number]` (TS) ↔ a 4-element list (Python), both normalized 0–1.
