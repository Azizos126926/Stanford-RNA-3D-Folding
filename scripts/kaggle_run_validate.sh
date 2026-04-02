#!/usr/bin/env bash
set -euo pipefail

python -m stanford_rna_3d_folding.cli validate   --config configs/protenix_inference.yaml   --train-sequences /kaggle/input/stanford-rna-3d-folding/train_sequences.csv   --train-labels /kaggle/input/stanford-rna-3d-folding/train_labels.csv   --output tm_scores.csv
