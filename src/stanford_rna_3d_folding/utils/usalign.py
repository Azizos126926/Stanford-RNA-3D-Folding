from __future__ import annotations

import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from stanford_rna_3d_folding.utils.pdb import write_xyz_to_pdb


def parse_usalign_for_tm_score(output: str) -> float:
    matches = re.findall(r"TM-score=\s+([\d.]+)", output)
    if len(matches) < 2:
        raise ValueError("Could not parse TM-score from US-align output")
    return float(matches[1])


def parse_usalign_for_transform(output: str) -> np.ndarray:
    matrix_lines: list[str] = []
    found_matrix = False
    for line in output.splitlines():
        if "The rotation matrix to rotate Structure_1 to Structure_2" in line:
            found_matrix = True
            continue
        if found_matrix and re.match(r"^\d+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+$", line):
            matrix_lines.append(line)
            continue
        if found_matrix and not line.strip():
            break

    if len(matrix_lines) != 3:
        raise ValueError("Could not parse transform matrix from US-align output")

    rotation_matrix = []
    for line in matrix_lines:
        parts = line.split()
        rotation_matrix.append(list(map(float, parts[1:])))
    return np.array(rotation_matrix)


def call_usalign(
    usalign_path: str,
    predict_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    verbose: bool = False,
) -> tuple[float, np.ndarray]:
    with TemporaryDirectory() as tmpdir:
        truth_pdb = Path(tmpdir) / "truth.pdb"
        predict_pdb = Path(tmpdir) / "predict.pdb"
        write_xyz_to_pdb(predict_df, predict_pdb, xyz_id=1)
        write_xyz_to_pdb(truth_df, truth_pdb, xyz_id=1)
        command = f"{usalign_path} {predict_pdb} {truth_pdb} -atom \" C1'\" -m -"
        output = os.popen(command).read()
        if verbose:
            print(output)
        return parse_usalign_for_tm_score(output), parse_usalign_for_transform(output)
