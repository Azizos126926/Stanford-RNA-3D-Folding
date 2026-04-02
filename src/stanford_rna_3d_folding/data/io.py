from __future__ import annotations

import pandas as pd


def load_sequences_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"target_id", "sequence"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required sequence columns: {sorted(missing)}")
    return df


def load_labels_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "ID" not in df.columns:
        raise ValueError("Labels CSV must contain an 'ID' column")
    df = df.copy()
    df["target_id"] = df["ID"].apply(lambda x: "_".join(str(x).split("_")[:-1]))
    return df


def get_truth_df(labels_df: pd.DataFrame, target_id: str) -> pd.DataFrame:
    truth_df = labels_df[labels_df["target_id"] == target_id].reset_index(drop=True)
    return truth_df
