from __future__ import annotations

import time

import numpy as np
import pandas as pd
from tqdm import tqdm

from stanford_rna_3d_folding.data.io import get_truth_df
from stanford_rna_3d_folding.utils.logging import get_logger
from stanford_rna_3d_folding.utils.pdb import parse_output_to_df
from stanford_rna_3d_folding.utils.usalign import call_usalign

logger = get_logger(__name__)


def run_validation(
    train_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    predictor,
    dataset,
    usalign_path: str,
    output_path: str,
    max_runtime_seconds: float | None = None,
) -> pd.DataFrame:
    start = time.time()
    train_df = train_df.copy()
    if "protenix_tm_score" not in train_df.columns:
        train_df["protenix_tm_score"] = np.nan

    for i, row in tqdm(list(train_df.iterrows()), total=len(train_df)):
        if pd.notna(train_df.loc[i, "protenix_tm_score"]):
            continue
        seq = row["sequence"]
        if len(seq) > 300:
            continue
        target_id = row["target_id"]
        truth_df = get_truth_df(labels_df, target_id)
        if "x_1" in truth_df.columns and int((~np.isnan(truth_df["x_1"])).sum()) < 3:
            continue
        try:
            data, _, error_message = dataset[i]  # pragma: no cover - runtime dependent
            if error_message:
                continue
            prediction = predictor.predict(data)
            result = parse_output_to_df(prediction.coordinates[:1], seq, target_id)
            tm_score, _ = call_usalign(usalign_path, result, truth_df, verbose=False)
            train_df.loc[i, "protenix_tm_score"] = tm_score
        except Exception as exc:  # noqa: BLE001
            logger.warning("Validation failed for %s: %s", target_id, exc)

        if max_runtime_seconds is not None and (time.time() - start) > max_runtime_seconds:
            logger.info("Stopping validation due to runtime limit")
            break

    train_df.to_csv(output_path, index=False)
    logger.info("Saved validation scores to %s", output_path)
    return train_df
