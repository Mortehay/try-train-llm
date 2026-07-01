#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AI_SETUP_REPO="https://github.com/VovaStasiuk/AI-Setup.git"
WORK_DIR="${TMPDIR:-/tmp}/ai-setup-try-train-llm"

if ! command -v git >/dev/null 2>&1; then
  echo "git is required to install AI Setup." >&2
  exit 1
fi

if [[ -d "$WORK_DIR/.git" ]]; then
  git -C "$WORK_DIR" pull --ff-only
else
  rm -rf "$WORK_DIR"
  git clone "$AI_SETUP_REPO" "$WORK_DIR"
fi

cd "$WORK_DIR"

./install.sh --dry-run --all
./install.sh --all
./install.sh --init-project "$ROOT_DIR"

echo "AI Setup installed and project files initialized for $ROOT_DIR"
