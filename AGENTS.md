# Refactoring Constraints

## Single Runtime Mode
- The system has exactly one runtime mode: the normal operating mode. There is no debug mode, no `sim`/`replay`/`live` split, no self-drive debug path, and no normal-vs-debug branches.
- Remove all CLI flags from `src/main.py` (no `argparse`, no `--*` parameters) and do not migrate removed options into config. Options such as mode selection, debug-task selection, `--max-seconds`, `--repeat-interval`, `--align-l/--align-height`, `--trace`, and `--config` are unnecessary and must be deleted; they are not config keys. Only the debug-stream port remains configurable (via config), alongside genuine runtime thresholds and device settings.
- Camera display is via the configured web debug-stream port (`frontend/` connects to that port). Do not add or restore local OpenCV windows or any local image-display path.

## Fail-Fast Runtime
- Camera and serial are mandatory. If either fails to open/connect, print the error and exit with a non-zero status.
- Do not add fallback paths, mock/sim bypasses, retry ladders, or separate error-handling branches for missing camera/serial. Remove obsolete mock/self-drive wiring unless still actively used by the single normal path.

## Object-Oriented Structure
- Prefer clear object encapsulation and composition over large `if/else` chains, long procedural functions, and scattered helper functions.
- Keep files reasonably short and split responsibilities (e.g. app orchestration, configuration, camera/serial devices, vision pipeline, task handling, debug stream, logging) into focused objects/modules.
- Keep `src/algorithms/` free of hardware, camera, or global-state coupling.

## Config and Logging
- Every config key must be actively consumed by runtime behavior. Remove parameters that are unused or kept only for display/comments; keep `config/default.yaml` comments and defaults consistent with loaded code.
- Logging must show actual measured values alongside the configured thresholds so thresholds can be tuned directly (for example frame differences, color fractions/runner-up ratios, ring radii/ring counts, predicted radius ranges, spacing/collinearity/scale deviations, timeouts, QR results, and relevant `l`/`h` inputs), not just pass/fail summaries.
- Print effective config values at startup and preserve structured logging support; actual-value logging should be present on both success and failure paths.

## Behavior Compatibility
- Preserve external behavior unless explicitly asked to change it: protocol frame format/byte lengths/CRC, status codes, request deduplication/retransmission semantics, coordinate-system directions and signs, and algorithm decisions must remain unchanged.
- Keep `python -m src.main` (now flagless) and `tools/` scripts usable; do not change config semantics without updating all readers.
- When changing protocol semantics or byte layout, update `docs/protocol.md` with the implementation. When changing the debug stream, update `docs/debug-stream.md` and `frontend/` together; `frontend/` must remain zero-build and depend only on that wire format.
- Refactor incrementally with behavior equivalence. Where no existing tests cover a change, add minimal verification or state explicitly that it is unverified; never claim tests passed without running them.
