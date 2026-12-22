# Changelog

All notable changes to **SentimentScope** are documented in this file.

## [0.2.0] - 2026-12-22

### Added
- `src/sentimentscope/baseline.py` providing a deterministic pure-stdlib bigram TF-IDF + LogisticRegression baseline (`TfidfLogisticBaseline`), classification metrics (Accuracy, Precision, Recall, F1, latency ms/sample), length/truncation (`<= 256` vs `> 256` tokens) and negation error-bucket evaluation, and optional `run_sklearn_baseline()` (`[baseline]` extra).
- `tests/test_baseline_and_buckets.py` covering deterministic baseline predictions, error-bucket assignment, metric calculations, and optional `scikit-learn` error handling.
- Input validation tests in `tests/test_classifier.py` for empty `texts=[]`, non-string items, non-finite probabilities, and rank-2 tensor invariants.
- Optional `[baseline]` (`scikit-learn>=1.4.0`) and `mypy>=1.10.0` dev dependencies in `pyproject.toml`.

### Changed
- Replaced `BertSentimentClassifier.__new__` dynamic closure indirection with explicit `nn.Module` composition compatible with lazy `torch` imports and strict `mypy` checking.
- Added empty-batch (`texts=[]`), non-string item, tensor rank-2, shape, and finite-probability invariants to `SentimentPredictor.predict`, `BertSentimentClassifier.forward`, and `build_prediction_record`.
- Broadened `[tool.ruff.lint]` in `pyproject.toml` to `["E", "F", "I", "UP", "B", "S110"]` and added `mypy src --ignore-missing-imports` to `.github/workflows/ci.yml` while keeping notebook stripped-output and `weights_only=True` checks intact.

## [0.1.0] - 2026-12-21

### Fixed
- Rewrote `README.md` to accurately reflect `bert-base-uncased` fine-tuning (`12` layers, `12` heads, `d_embed=768`, `MAX_LENGTH=256`, `dropout=0.2`, `lr=2e-5`, `2` epochs, **91.57%** test accuracy) and clearly label unused scratch Transformer cells.
- Stripped all saved outputs and execution counts from `SentimentScope_starter.ipynb`, removing a leaked local Windows user path from a `TqdmWarning`.
- Added `weights_only=True` to both `torch.load(...)` calls.

### Added
- `.github/workflows/ci.yml` (`permissions: contents: read`, notebook JSON/output-stripped/`weights_only=True`/OS-path checks, `ruff==0.17.7`).
- `.pre-commit-config.yaml` (`pre-commit 4.7.0`, `ruff 0.17.7`, stripped-notebook hook).
- `SECURITY.md`.
