from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ExperimentConfig:
    model_type: str = "protenix"
    validation: bool = False
    seed: int = 3407


@dataclass(slots=True)
class PathsConfig:
    data_root: str
    protenix_data_root: str
    checkpoint_path: str
    output_dir: str = "output"
    submission_path: str = "submission.csv"
    usalign_path: str = "USalign"
    rhofold_dir: str = ""


@dataclass(slots=True)
class ProtenixConfig:
    use_msa: bool = False
    n_cycle: int = 10
    n_sample: int = 5
    n_step: int = 225
    c1_atom_token_index: int = 12
    fill_on_failure: float = 0.0


@dataclass(slots=True)
class AppConfig:
    experiment: ExperimentConfig
    paths: PathsConfig
    protenix: ProtenixConfig

    @property
    def output_dir(self) -> Path:
        return Path(self.paths.output_dir)


def _section(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise TypeError(f"Expected '{key}' to be a mapping, got {type(value)!r}")
    return value


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    return AppConfig(
        experiment=ExperimentConfig(**_section(payload, "experiment")),
        paths=PathsConfig(**_section(payload, "paths")),
        protenix=ProtenixConfig(**_section(payload, "protenix")),
    )
