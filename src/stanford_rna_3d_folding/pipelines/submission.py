from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from stanford_rna_3d_folding.models.protenix import PredictionResult
from stanford_rna_3d_folding.utils.logging import get_logger
from stanford_rna_3d_folding.utils.pdb import parse_output_to_df

logger = get_logger(__name__)

SUBMISSION_COLUMNS = [
    "ID", "resname", "resid",
    "x_1", "y_1", "z_1",
    "x_2", "y_2", "z_2",
    "x_3", "y_3", "z_3",
    "x_4", "y_4", "z_4",
    "x_5", "y_5", "z_5",
]


def empty_prediction_frame(target_id: str, sequence: str, fill_value: float = 0.0) -> pd.DataFrame:
    rows = []
    for resid, residue in enumerate(sequence, start=1):
        rows.append([target_id, residue, resid] + [fill_value] * 15)
    return pd.DataFrame(rows, columns=SUBMISSION_COLUMNS)


def format_submission_ids(df: pd.DataFrame) -> pd.DataFrame:
    formatted = df.copy()
    formatted["ID"] = formatted.apply(lambda row: f"{row.ID}_{int(row.resid)}", axis=1)
    return formatted


def prediction_to_frame(prediction: PredictionResult, sequence: str, target_id: str) -> pd.DataFrame:
    frame = parse_output_to_df(prediction.coordinates, sequence, target_id)
    return format_submission_ids(frame)


def run_submission(
    sequences_df: pd.DataFrame,
    predictor,
    dataset,
    output_path: str | Path,
    fill_on_failure: float = 0.0,
) -> pd.DataFrame:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_frames: list[pd.DataFrame] = []
    for idx, row in tqdm(list(sequences_df.iterrows()), total=len(sequences_df)):
        target_id = row["target_id"]
        sequence = row["sequence"]
        try:
            data, _, error_message = dataset[idx]  # pragma: no cover - runtime dependent
            if error_message:
                raise RuntimeError(error_message)
            prediction = predictor.predict(data)
            result = prediction_to_frame(prediction, sequence, target_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to predict %s: %s", target_id, exc)
            result = format_submission_ids(empty_prediction_frame(target_id, sequence, fill_on_failure))
        all_frames.append(result)

    submission_df = pd.concat(all_frames, ignore_index=True)
    submission_df.to_csv(output_path, index=False)
    logger.info("Saved submission to %s", output_path)
    return submission_df
