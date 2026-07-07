"""CLI: enroll a face artifact.

Examples:
    python -m enroll --input-dir workspace/enroll            # from saved images
    python -m enroll --source webcam --num-frames 30         # capture live
    python -m enroll --source http --camera-url http://192.168.1.50/capture
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from common.artifact import save_artifact
from common.config import load_config
from common.embedder import InsightFaceEmbedder
from common.frames import FrameSource, create_frame_source
from enroll.core import run_enroll


def parse_args(argv=None):
    cfg = load_config()
    p = argparse.ArgumentParser(description="Enroll a face artifact for recognize-me")
    p.add_argument("--source", choices=["dir", "webcam", "http"], default="dir")
    p.add_argument("--input-dir", default="workspace/enroll",
                   help="Directory of reference images (when --source dir)")
    p.add_argument("--num-frames", type=int, default=30,
                   help="Frames to capture (when --source webcam)")
    p.add_argument("--camera-index", type=int, default=cfg.camera_index)
    p.add_argument("--camera-url", default=cfg.camera_url,
                   help="Full snapshot/stream endpoint URL (when --source http); "
                        "mode/TLS/auth come from CAMERA_* env vars")
    p.add_argument("--holdout", type=float, default=0.2)
    p.add_argument("--models-dir", default=cfg.models_dir)
    p.add_argument("--version", default=cfg.artifact_version)
    p.add_argument("--threshold", type=float, default=cfg.default_threshold)
    p.add_argument("--model", default=cfg.model_name)
    p.add_argument("--det-size", type=int, default=cfg.det_size)
    return p.parse_args(argv)


def build_source(args, cfg) -> FrameSource:
    """Map CLI args (+ CAMERA_* config) to a frame source."""
    if args.source == "webcam":
        return create_frame_source("webcam", camera_index=args.camera_index,
                                   max_frames=args.num_frames)
    if args.source == "http":
        return create_frame_source("http", url=args.camera_url,
                                   http_mode=cfg.camera_http_mode,
                                   max_frames=args.num_frames,
                                   tls_verify=cfg.camera_tls_verify,
                                   tls_ca=cfg.camera_tls_ca or None,
                                   auth=cfg.camera_auth or None)
    return create_frame_source("dir", input_dir=args.input_dir)


def main(argv=None) -> int:
    args = parse_args(argv)

    source = build_source(args, load_config())

    embedder = InsightFaceEmbedder(model_name=args.model, det_size=args.det_size,
                                   root=args.models_dir)

    print(f"[*] Enrolling from {args.source} (holdout={args.holdout})...")
    try:
        result = run_enroll(source, embedder, holdout_fraction=args.holdout)
    finally:
        source.close()

    # Intra-set spread: mean pairwise distance among enrolled embeddings (sanity).
    spread = _mean_pairwise_distance(result.embeddings)

    path = save_artifact(
        models_dir=args.models_dir, version=args.version,
        embeddings=result.embeddings, holdout=result.holdout,
        model_name=args.model, threshold=args.threshold,
        extra={"holdout_fraction": args.holdout,
               "enroll_source": args.source,
               "intra_set_mean_distance": round(spread, 4)},
    )

    print(f"[+] frames seen : {result.n_frames}")
    print(f"[+] faces found : {result.n_faces}")
    print(f"[+] enrolled    : {result.embeddings.shape[0]}  (dim={result.embeddings.shape[1]})")
    print(f"[+] held out    : {result.holdout.shape[0]}")
    print(f"[+] intra-set mean cosine distance: {spread:.4f}")
    print(f"[+] artifact    : {path}")
    return 0


def _mean_pairwise_distance(embeddings: np.ndarray) -> float:
    from common.matching import cosine_distance

    n = embeddings.shape[0]
    if n < 2:
        return 0.0
    dists = [cosine_distance(embeddings[i], embeddings[j])
             for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(dists))


if __name__ == "__main__":
    sys.exit(main())
