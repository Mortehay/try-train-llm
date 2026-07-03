import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"


def _text() -> str:
    return README.read_text(encoding="utf-8")


def test_readme_exists():
    assert README.is_file(), "README.md missing at repo root"


def test_has_required_sections():
    t = _text()
    for heading in [
        "# recognize-me",
        "## What it is",
        "## Architecture",
        "## Quickstart",
        "## How it works",
        "## Tech stack",
        "## Status",
        "## Commands",
        "## Repo layout",
    ]:
        assert heading in t, f"missing section: {heading}"


def test_pipeline_ports_present():
    t = _text()
    for port in ("8950", "8951", "8960"):
        assert port in t, f"missing port: {port}"


def test_make_commands_are_real_targets():
    t = _text()
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = set(re.findall(r"^([a-zA-Z][\w-]*):", makefile, re.M))
    # Match `make <target>`: any hyphenated target, or a known single-word target.
    referenced = set(re.findall(
        r"make ((?:[a-z0-9]+-[\w-]+)|serve|eval|test|dashboard|build|shell|clean)\b", t))
    missing = referenced - targets
    assert not missing, f"README references non-existent make targets: {missing}"


def test_status_names_vlm_and_caveat():
    t = _text()
    m = re.search(r"## Status\b(.*?)(?:\n## |\Z)", t, re.S)
    assert m, "no Status section found"
    status = m.group(1).lower()
    assert "unverified" in status or "in progress" in status, "Status must flag unverified work"
    assert "smolvlm" in status or "vlm" in status, "Status must mention the VLM describe path"
    assert "re-enroll" in status or "pose" in status, "Status must mention the recognition caveat"


def test_linked_repo_paths_resolve():
    t = _text()
    for link in re.findall(r"\]\((\.ai/[^)#]*|docs/[^)#]*)\)", t):
        assert (ROOT / link).exists(), f"broken repo link: {link}"
