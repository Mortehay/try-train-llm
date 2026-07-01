# Agent Instructions

Project instructions override global skills. Read this file first, then load only the linked files needed for the task.

## Project context

- Architecture and domain: `.ai/project-context.md`
- Tech stack and commands: `.ai/tech-stack.md`, `.ai/commands.md`
- Visual design: `.ai/DESIGN.md`, `.ai/styleguide.md`
- Specs and decisions: `.ai/specs/`, `.ai/decisions/`

## Project skills

- Video stream analysis: `.agents/skills/video-stream-analyzer/SKILL.md`

## Working rules

- Use existing project patterns before introducing new ones.
- Keep changes scoped to the request.
- Verify with the narrowest meaningful test/check.
- If design direction is unclear, ask before guessing.
- For vague features or product/design decisions, use global `grill-with-context`
  before planning and ask before writing project doc updates.
