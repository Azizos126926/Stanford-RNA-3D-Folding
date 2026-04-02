#!/usr/bin/env bash
set -euo pipefail

python -m stanford_rna_3d_folding.cli predict   --config configs/protenix_inference.yaml   --sequences /kaggle/input/stanford-rna-3d-folding/test_sequences.csv   --output submission.csv
