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


def test_postprocess_rescales_normalized_coord_export():
    # Some YOLOv8 ONNX exports emit box coords normalized to 0..1 of the input
    # instead of input-size pixels. cx/cy/w/h below (all <= 1.5) must be rescaled by
    # input_size so the decoded box matches the pixel-space case (270..370 / 640).
    out = _output_with_box(0.5, 0.5, 100 / 640, 100 / 640, cls=0, score=0.9)
    dets = postprocess(out, scale=1.0, pad_x=0.0, pad_y=0.0, w=640, h=640,
                       conf_thr=0.35, iou_thr=0.45, max_det=20, input_size=640)
    assert len(dets) == 1 and dets[0]["label"] == "person"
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


def test_postprocess_keeps_overlapping_different_classes():
    out = _output_with_box(320, 320, 100, 100, cls=0, score=0.9)   # person
    out[0, 0, 1], out[0, 1, 1], out[0, 2, 1], out[0, 3, 1] = 320, 320, 100, 100  # same box
    out[0, 4 + 27, 1] = 0.8   # class 27 == "tie", fully overlapping the person
    dets = postprocess(out, 1.0, 0.0, 0.0, 640, 640, 0.35, 0.45, 20)
    labels = sorted(d["label"] for d in dets)
    assert labels == ["person", "tie"]   # both survive class-aware NMS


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
