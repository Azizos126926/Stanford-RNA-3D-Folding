from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from stanford_rna_3d_folding.data.io import load_labels_csv, load_sequences_csv
from stanford_rna_3d_folding.models.protenix import MissingDependencyError, ProtenixPredictor
from stanford_rna_3d_folding.pipelines.submission import run_submission
from stanford_rna_3d_folding.pipelines.validation import run_validation
from stanford_rna_3d_folding.settings import load_config
from stanford_rna_3d_folding.utils.logging import get_logger
from stanford_rna_3d_folding.utils.seed import seed_everything

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stanford RNA 3D Folding CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    predict = subparsers.add_parser("predict", help="Run test inference and write submission CSV")
    predict.add_argument("--config", required=True)
    predict.add_argument("--sequences", required=True)
    predict.add_argument("--output", required=True)

    validate = subparsers.add_parser("validate", help="Run validation and compute TM-scores")
    validate.add_argument("--config", required=True)
    validate.add_argument("--train-sequences", required=True)
    validate.add_argument("--train-labels", required=True)
    validate.add_argument("--output", required=True)
    validate.add_argument("--max-runtime-seconds", type=float, default=None)

    inspect = subparsers.add_parser("inspect-config", help="Print resolved configuration")
    inspect.add_argument("--config", required=True)
    return parser


def _ensure_runtime_paths(cfg) -> None:
    if cfg.paths.rhofold_dir:
        sys.path.append(cfg.paths.rhofold_dir)
    os.environ.setdefault("PROTENIX_DATA_ROOT_DIR", cfg.paths.protenix_data_root)


def _make_dataset(seq_df, output_dir: str, use_msa: bool):
    try:
        from protenix.data.infer_data_pipeline import InferenceDataset  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        raise MissingDependencyError(
            "Protenix data pipeline is unavailable. Install Protenix and ensure it is on PYTHONPATH."
        ) from exc

    class RuntimeDictDataset(InferenceDataset):
        def __init__(self, seq_list: list[str], dump_dir: str, id_list: list[str], use_msa: bool = False) -> None:
            self.dump_dir = dump_dir
            self.use_msa = use_msa
            self.inputs = [
                {
                    "sequences": [{"rnaSequence": {"sequence": seq, "count": 1}}],
                    "name": target_id,
                }
                for target_id, seq in zip(id_list, seq_list, strict=True)
            ]

    return RuntimeDictDataset(
        seq_df["sequence"].tolist(),
        dump_dir=output_dir,
        id_list=seq_df["target_id"].tolist(),
        use_msa=use_msa,
    )


def cmd_predict(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    seed_everything(cfg.experiment.seed)
    _ensure_runtime_paths(cfg)

    seq_df = load_sequences_csv(args.sequences)
    predictor = ProtenixPredictor(cfg)
    dataset = _make_dataset(seq_df, output_dir=cfg.paths.output_dir, use_msa=cfg.protenix.use_msa)
    run_submission(seq_df, predictor, dataset, args.output, fill_on_failure=cfg.protenix.fill_on_failure)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    seed_everything(cfg.experiment.seed)
    _ensure_runtime_paths(cfg)

    train_df = load_sequences_csv(args.train_sequences)
    labels_df = load_labels_csv(args.train_labels)
    predictor = ProtenixPredictor(cfg)
    dataset = _make_dataset(train_df, output_dir=cfg.paths.output_dir, use_msa=cfg.protenix.use_msa)
    run_validation(
        train_df=train_df,
        labels_df=labels_df,
        predictor=predictor,
        dataset=dataset,
        usalign_path=cfg.paths.usalign_path,
        output_path=args.output,
        max_runtime_seconds=args.max_runtime_seconds,
    )
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    print(cfg)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers: dict[str, Any] = {
        "predict": cmd_predict,
        "validate": cmd_validate,
        "inspect-config": cmd_inspect,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
