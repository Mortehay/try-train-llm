"""CLI: calibrate the match threshold from an artifact's held-out embeddings.

    python -m eval                 # report + persist recommended threshold
    python -m eval --no-apply      # report only, do not modify the manifest
"""
from __future__ import annotations

import argparse
import sys

from common.artifact import load_artifact, update_threshold
from common.config import load_config
from eval.core import (default_thresholds, frr_table, holdout_min_distances,
                       recommend_threshold)


def parse_args(argv=None):
    cfg = load_config()
    p = argparse.ArgumentParser(description="Calibrate recognize-me threshold (Slice 2)")
    p.add_argument("--models-dir", default=cfg.models_dir)
    p.add_argument("--version", default=cfg.artifact_version)
    p.add_argument("--margin", type=float, default=0.02)
    p.add_argument("--max-cap", type=float, default=0.55)
    p.add_argument("--no-apply", action="store_true",
                   help="report only; do not write the recommended threshold")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    artifact = load_artifact(args.models_dir, args.version)

    n_hold = artifact.holdout.shape[0]
    if n_hold == 0:
        print("[!] No held-out embeddings in this artifact; cannot calibrate.")
        print("    Re-enroll with a non-zero --holdout to enable eval.")
        return 1

    distances = holdout_min_distances(artifact.reference, artifact.holdout)
    rec = recommend_threshold(distances, margin=args.margin, max_cap=args.max_cap)

    print(f"[*] Artifact {args.version}: {artifact.reference.embeddings.shape[0]} enrolled, "
          f"{n_hold} held-out (current threshold {artifact.threshold})")
    print(f"[*] Held-out min-distances: min={distances.min():.4f} "
          f"mean={distances.mean():.4f} max={distances.max():.4f}")
    print("\n    threshold   false-reject-rate")
    for t, frr in frr_table(distances, default_thresholds()):
        marker = "  <- recommended" if abs(t - rec.threshold) < 0.025 else ""
        print(f"    {t:>6.2f}      {frr:>5.0%}{marker}")

    print(f"\n[+] recommended threshold: {rec.threshold} "
          f"(FRR {rec.frr_at_threshold:.0%}, max holdout distance {rec.max_holdout_distance})")
    if rec.capped:
        print(f"[!] recommendation was capped at --max-cap={args.max_cap}; residual "
              f"false-rejects remain. Raising it risks false-accepts (unmeasured).")

    if args.no_apply:
        print("[*] --no-apply: manifest unchanged.")
    else:
        update_threshold(args.models_dir, args.version, rec.threshold)
        print(f"[+] persisted threshold {rec.threshold} to {args.version}.manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
