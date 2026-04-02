import numpy as np

from stanford_rna_3d_folding.utils.usalign import parse_usalign_for_tm_score, parse_usalign_for_transform


SAMPLE_OUTPUT = """
TM-score= 0.12345
TM-score= 0.67890
The rotation matrix to rotate Structure_1 to Structure_2
1  1.0 0.0 0.0 0.1
2  0.0 1.0 0.0 0.2
3  0.0 0.0 1.0 0.3

"""


def test_parse_tm_score() -> None:
    assert parse_usalign_for_tm_score(SAMPLE_OUTPUT) == 0.67890


def test_parse_transform() -> None:
    transform = parse_usalign_for_transform(SAMPLE_OUTPUT)
    assert transform.shape == (3, 4)
    assert np.isclose(transform[0, 0], 1.0)
    assert np.isclose(transform[2, 3], 0.3)
