# Architecture

## Intent
The notebook performed three jobs at once:
- environment bootstrapping,
- model inference,
- competition-specific output formatting.

This refactor separates those concerns.

## Layers
### `settings.py`
Centralized configuration loading via YAML + dataclasses.

### `data/`
Dataset loading and Protenix input construction.

### `models/`
Thin wrapper around Protenix runtime and checkpoint configuration.

### `pipelines/`
High-level workflows:
- `submission.py` for test inference and CSV creation,
- `validation.py` for TM-score evaluation on train labels.

### `utils/`
Reusable helpers for:
- deterministic seeding,
- PDB export,
- US-align parsing,
- logging and IO helpers.

## Why this matters
This makes it easier to:
- unit test non-model code,
- review inference logic without Kaggle shell noise,
- swap the model backend later,
- integrate into a larger MLOps-style workflow.
