# 0002 — AGENTS.md and CLAUDE.md intentionally differ

- **Status:** accepted
- **Date:** 2026-06-09

## Context

AI-Setup audits flag that `AGENTS.md` and `CLAUDE.md` are not byte-identical
(`cmp -s` differs) and ask whether it's intentional.

## Decision

It is intentional. `AGENTS.md` is the shared, full instruction index for all agents.
`CLAUDE.md` is the canonical "small Claude-specific wrapper" — it points Claude Code at
`AGENTS.md` and holds only Claude-only notes. This is one of the two layouts the AI-Setup
standard explicitly allows ("mirror of AGENTS.md **or** small Claude-specific wrapper").

## Consequences

- Future audits will keep flagging the difference; treat it as a known false positive.
- Do **not** force-sync `CLAUDE.md` to `AGENTS.md`. Shared rules belong in `AGENTS.md`;
  only genuinely Claude-specific guidance goes in `CLAUDE.md`.
