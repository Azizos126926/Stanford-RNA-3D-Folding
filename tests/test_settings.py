from pathlib import Path

from stanford_rna_3d_folding.settings import load_config


def test_load_config(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
experiment:
  model_type: protenix
paths:
  data_root: /data
  protenix_data_root: /weights
  checkpoint_path: /weights/model.pt
protenix:
  use_msa: false
""".strip(),
        encoding="utf-8",
    )
    cfg = load_config(config_path)
    assert cfg.experiment.model_type == "protenix"
    assert cfg.paths.data_root == "/data"
    assert cfg.protenix.n_step == 225
