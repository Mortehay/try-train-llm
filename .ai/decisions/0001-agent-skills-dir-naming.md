# 0001 — Project skill lives under `.agent/` (singular)

- **Status:** observed, not yet reconciled
- **Date:** 2026-06-09

## Context

The project skill is at `.agent/skills/video-stream-analyzer/SKILL.md` (singular `.agent`).
The AI-Setup canonical layout uses `.agents/skills/` (plural).

## Decision / open question

Left as `.agent/` for now to avoid breaking the relative links in `SKILL.md`
(`../../../scripts/capture.py`, etc.). If standardizing to the canonical `.agents/`,
rename with `git mv .agent .agents` — link depth is unchanged so the `../../../`
references stay valid — and update any tooling that looks for `.agent/` literally
(none currently does).

## Consequences

- Tools expecting the plural `.agents/skills/` convention may not auto-discover the skill.
- Revisit when adding a second project skill or wiring skill auto-discovery.
