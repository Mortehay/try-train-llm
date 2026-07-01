# Styleguide

Use this for code and product conventions that are not covered elsewhere.

## Code style

- Python: stdlib + OpenCV, no framework. `argparse` CLIs with a `main()` entrypoint and
  `if __name__ == "__main__": main()`.
- Status output uses `[*]` (info), `[+]` (progress), `[!]` (error) prefixes.
- Release resources in `finally` (e.g. `cap.release()`).
- Don't invent conventions the code doesn't follow — extend this list as real patterns emerge.

## UI style

See `.ai/DESIGN.md`. This project is currently a headless CLI/Docker pipeline with no UI.
