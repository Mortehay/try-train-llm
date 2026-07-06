"""General object detector (YOLOv8n, ONNX/CPU) — mirrors the Embedder abstraction.

Turns a frame into a list of detections (bbox normalized 0..1, label, confidence).
The InsightFace face pipeline is untouched; this is an independent, optional model
behind the dashboard's Object-detection switch. Kept small so a fake stands in for
tests and the ONNX model only loads in production.
"""
from __future__ import annotations

import logging
import os
from collections import Counter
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
                max_det: int, input_size: int = 640) -> List[Detection]:
    pred = np.squeeze(output, 0).T          # (anchors, 84)
    boxes_cxcywh = pred[:, :4]
    scores_all = pred[:, 4:]                # (anchors, 80)
    class_ids = scores_all.argmax(1)
    confs = scores_all.max(1)
    mask = confs >= conf_thr
    if not mask.any():
        return []
    boxes_cxcywh, class_ids, confs = boxes_cxcywh[mask], class_ids[mask], confs[mask]
    # Some YOLOv8 ONNX exports emit box coords normalized to 0..1 of the model
    # input instead of in input-size pixels. The letterbox-undo below works in
    # input-size pixel space, so rescale the normalized case first. A real box in
    # a 640px input always has cx/cy in the hundreds, so a max of <= 1.5
    # unambiguously marks a normalized export.
    if boxes_cxcywh.size and float(boxes_cxcywh.max()) <= 1.5:
        boxes_cxcywh = boxes_cxcywh * float(input_size)
    cx, cy, bw, bh = boxes_cxcywh.T
    x1 = (cx - bw / 2 - pad_x) / scale
    y1 = (cy - bh / 2 - pad_y) / scale
    x2 = (cx + bw / 2 - pad_x) / scale
    y2 = (cy + bh / 2 - pad_y) / scale
    xyxy = np.stack([x1, y1, x2, y2], axis=1)
    # Class-aware NMS: offset each class into its own coordinate band so boxes of
    # different classes never suppress each other (standard batched-NMS trick).
    max_coord = float(xyxy.max()) if xyxy.size else 0.0
    offsets = class_ids.astype(np.float32) * (max_coord + 1.0)
    keep = _nms(xyxy + offsets[:, None], confs, iou_thr)[:max_det]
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
        try:
            import onnxruntime as ort

            self._session = ort.InferenceSession(
                self.model_path, providers=["CPUExecutionProvider"])
        except Exception:
            _log.warning("object-detection model failed to load from %s; overlay disabled",
                         self.model_path, exc_info=True)
            self._load_failed = True
            return None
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
                               self.conf, self.iou, self.max_det, self.input_size)
        except Exception:
            _log.warning("object detection failed", exc_info=True)
            return []
