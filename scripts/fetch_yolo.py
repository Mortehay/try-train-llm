"""Download yolov8n.onnx into MODELS_DIR (idempotent, cached like buffalo_l).

Default source: Xenova/yolov8n on Hugging Face — a canonical public YOLOv8n ONNX
export with the standard image input ``(1,3,640,640)`` and output ``(1,84,8400)``
this detector expects. Override with YOLO_ONNX_URL if the pin moves or you prefer a
mirror. Manual fallback (no torch in this repo):
    pip install ultralytics && yolo export model=yolov8n.pt format=onnx opset=12
    mv yolov8n.onnx "$MODELS_DIR/yolov8n.onnx"

The detector degrades gracefully (no boxes + one log line) if the file is absent or
fails to load, so a bad pin never crashes the recognizer.
"""
from __future__ import annotations

import os
import sys
import urllib.request

URL = os.environ.get(
    "YOLO_ONNX_URL",
    "https://huggingface.co/Xenova/yolov8n/resolve/main/onnx/model.onnx",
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
