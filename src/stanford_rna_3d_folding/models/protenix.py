from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from stanford_rna_3d_folding.settings import AppConfig


class MissingDependencyError(RuntimeError):
    """Raised when optional Protenix dependencies are unavailable."""


@dataclass(slots=True)
class PredictionResult:
    coordinates: Any


class ProtenixPredictor:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.runner = None
        self.update_inference_configs = None
        self._load_runtime()

    def _load_runtime(self) -> None:
        os.environ.setdefault("PROTENIX_DATA_ROOT_DIR", self.config.paths.protenix_data_root)
        try:
            from configs.configs_base import configs as configs_base  # type: ignore
            from configs.configs_data import data_configs  # type: ignore
            from configs.configs_inference import inference_configs  # type: ignore
            from protenix.config.config import parse_configs  # type: ignore
            from runner.inference import InferenceRunner, update_inference_configs  # type: ignore
        except Exception as exc:  # pragma: no cover - environment dependent
            raise MissingDependencyError(
                "Protenix runtime is not installed. Install the upstream Protenix package "
                "and expose its configs/modules on PYTHONPATH before running inference."
            ) from exc

        configs_base["use_deepspeed_evo_attention"] = (
            os.environ.get("USE_DEEPSPEED_EVO_ATTENTION", "false") == "true"
        )
        configs_base["model"]["N_cycle"] = self.config.protenix.n_cycle
        configs_base["sample_diffusion"]["N_sample"] = self.config.protenix.n_sample
        configs_base["sample_diffusion"]["N_step"] = self.config.protenix.n_step
        inference_configs["load_checkpoint_path"] = self.config.paths.checkpoint_path
        configs = {**configs_base, **{"data": data_configs}, **inference_configs}
        parsed = parse_configs(configs=configs, fill_required_with_null=True)
        self.runner = InferenceRunner(parsed)
        self.update_inference_configs = update_inference_configs
        self._base_configs = parsed

    def predict(self, data: dict[str, Any]) -> PredictionResult:
        if self.runner is None or self.update_inference_configs is None:
            raise RuntimeError("Protenix runner is not initialized")
        new_configs = self.update_inference_configs(self._base_configs, data["N_token"].item())
        self.runner.update_model_configs(new_configs)
        prediction = self.runner.predict(data)
        coordinates = prediction["coordinate"][:, data["input_feature_dict"]["atom_to_tokatom_idx"] == self.config.protenix.c1_atom_token_index]
        return PredictionResult(coordinates=coordinates)
