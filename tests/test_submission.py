import pandas as pd

from stanford_rna_3d_folding.pipelines.submission import empty_prediction_frame, format_submission_ids


def test_empty_prediction_frame_shape() -> None:
    frame = empty_prediction_frame("rna_1", "AUG", fill_value=0.0)
    assert list(frame.columns[:3]) == ["ID", "resname", "resid"]
    assert frame.shape == (3, 18)


def test_format_submission_ids() -> None:
    frame = pd.DataFrame(
        {
            "ID": ["rna_1", "rna_1"],
            "resname": ["A", "U"],
            "resid": [1, 2],
            "x_1": [0.0, 0.0], "y_1": [0.0, 0.0], "z_1": [0.0, 0.0],
            "x_2": [0.0, 0.0], "y_2": [0.0, 0.0], "z_2": [0.0, 0.0],
            "x_3": [0.0, 0.0], "y_3": [0.0, 0.0], "z_3": [0.0, 0.0],
            "x_4": [0.0, 0.0], "y_4": [0.0, 0.0], "z_4": [0.0, 0.0],
            "x_5": [0.0, 0.0], "y_5": [0.0, 0.0], "z_5": [0.0, 0.0],
        }
    )
    formatted = format_submission_ids(frame)
    assert formatted.loc[0, "ID"] == "rna_1_1"
    assert formatted.loc[1, "ID"] == "rna_1_2"
