# Changelog

All notable changes to **SentimentScope** are documented in this file.

## [0.1.0] - 2026-12-21

### Fixed
- Rewrote `README.md` to accurately reflect `bert-base-uncased` fine-tuning (`12` layers, `12` heads, `d_embed=768`, `MAX_LENGTH=256`, `dropout=0.2`, `lr=2e-5`, `2` epochs, **91.57%** test accuracy) and clearly label unused scratch Transformer cells.
- Stripped all saved outputs and execution counts from `SentimentScope_starter.ipynb`, removing a leaked local Windows user path from a `TqdmWarning`.
- Added `weights_only=True` to both `torch.load(...)` calls.

### Added
- `.github/workflows/ci.yml` (`permissions: contents: read`, notebook JSON/output-stripped/`weights_only=True`/OS-path checks, `ruff==0.17.7`).
- `.pre-commit-config.yaml` (`pre-commit 4.7.0`, `ruff 0.17.7`, stripped-notebook hook).
- `SECURITY.md`.
