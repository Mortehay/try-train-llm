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
