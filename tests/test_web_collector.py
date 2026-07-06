from web.collector import Collector


def _log(msg): return {"type": "log", "source": "recognizer", "message": msg}
def _event(me): return {"type": "event", "source": "recognizer", "is_me": me}
def _frame(b): return {"type": "frame", "source": "recognizer", "jpeg_b64": b}


def test_records_and_snapshots_by_type():
    c = Collector()
    c.record(_log("a"))
    c.record(_event(True))
    c.record(_frame("XX"))
    snap = c.snapshot()
    assert snap["type"] == "snapshot"
    assert snap["logs"] == [_log("a")]
    assert snap["events"] == [_event(True)]
    assert snap["frame"] == _frame("XX")


def test_latest_frame_only_keeps_newest():
    c = Collector()
    c.record(_frame("OLD"))
    c.record(_frame("NEW"))
    assert c.snapshot()["frame"]["jpeg_b64"] == "NEW"


def test_ring_buffers_respect_maxlen():
    c = Collector(max_events=2, max_logs=2)
    for i in range(5):
        c.record(_log(str(i)))
        c.record(_event(i % 2 == 0))
    snap = c.snapshot()
    assert [m["message"] for m in snap["logs"]] == ["3", "4"]
    assert len(snap["events"]) == 2


def test_unknown_type_ignored():
    c = Collector()
    c.record({"type": "bogus"})
    snap = c.snapshot()
    assert snap["logs"] == [] and snap["events"] == [] and snap["frame"] is None


def test_detections_retained_capped_and_in_snapshot():
    from web.collector import Collector
    c = Collector()
    for i in range(25):
        c.record({"type": "detection", "ts": i, "jpeg_b64": "x",
                  "description": None, "confidence": 0.5})
    snap = c.snapshot()
    assert len(snap["detections"]) == 20
    assert snap["detections"][-1]["ts"] == 24   # newest kept, oldest evicted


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
