# Stanford RNA 3D Folding — Modular Protenix Inference Project

> Refactored from a single Kaggle notebook into a maintainable, production-style Python project.

## Result
- **Competition:** Stanford RNA 3D Folding
- **Outcome:** Bronze Medal on Kaggle
- **Approach:** Protenix-based inference pipeline with optional validation using US-align TM-score evaluation

## Overview
This repository packages the original notebook workflow into a cleaner codebase that is easier to review, run, extend, and ship.

The core pipeline is:
1. Load RNA sequences from the Stanford RNA 3D Folding competition dataset.
2. Build Protenix-compatible inference inputs.
3. Run structure prediction with configurable diffusion / sampling settings.
4. Extract C1' coordinates for RNA residues.
5. Export Kaggle-ready submission files.
6. Optionally evaluate validation sequences with US-align TM-score.

## Why this refactor
The original project was stored as a single notebook. That is convenient for experimentation, but it is hard to:
- review as a codebase,
- rerun in a reproducible way,
- test individual components,
- isolate environment-specific logic,
- present as a mature ML engineering project.

This version turns the notebook into:
- a proper Python package,
- CLI entrypoints,
- explicit configuration files,
- reusable utility modules,
- basic tests,
- cleaner documentation.

## Repository layout
```text
stanford_rna_3d_folding_project/
├── configs/
│   └── protenix_inference.yaml
├── docs/
│   └── architecture.md
├── notebooks/
│   └── unfinetuned-protenix.ipynb
├── scripts/
│   ├── kaggle_run_predict.sh
│   └── kaggle_run_validate.sh
├── src/stanford_rna_3d_folding/
│   ├── cli.py
│   ├── settings.py
│   ├── data/
│   ├── models/
│   ├── pipelines/
│   └── utils/
├── tests/
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Quick start
### 1) Create an environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 2) Configure paths
Edit `configs/protenix_inference.yaml` so the dataset root, checkpoint path, and optional US-align binary point to your environment.

### 3) Generate a submission
```bash
python -m stanford_rna_3d_folding.cli predict   --config configs/protenix_inference.yaml   --sequences /kaggle/input/stanford-rna-3d-folding/test_sequences.csv   --output submission.csv
```

### 4) Run validation
```bash
python -m stanford_rna_3d_folding.cli validate   --config configs/protenix_inference.yaml   --train-sequences /kaggle/input/stanford-rna-3d-folding/train_sequences.csv   --train-labels /kaggle/input/stanford-rna-3d-folding/train_labels.csv   --output tm_scores.csv
```

## Design notes
- The project keeps the original notebook for provenance.
- Protenix-specific imports are isolated behind a model wrapper so the rest of the codebase stays readable and testable.
- Submission formatting and structure utilities are separated from model execution.
- Kaggle assumptions are preserved, but path handling is now centralized in config.

## Limitations
- The project still depends on external model checkpoints and third-party packages that are usually mounted in Kaggle.
- The Protenix runtime itself is not vendored here.
- Exact leaderboard reproduction still depends on matching the original runtime environment.

## Scientific bibliography
1. Stanford RNA 3D Folding competition overview, Kaggle.
2. He S. et al. **Ribonanza: deep learning of RNA structure through dual crowdsourcing.** *Nature* (2024).
3. ByteDance AML AI4Science Team. **Protenix: Advancing Structure Prediction Through a Comprehensive AlphaFold3 Reproduction.** bioRxiv (2025).
4. Gong C. et al. **Protenix-Mini: Efficient Structure Predictor via Compact Architecture, Few-Step Diffusion and Switchable pLM.** arXiv (2025).

## Credit
This repo is a structural refactor of the original competition notebook, preserving its core workflow while making it easier to read like a senior-level ML project.
