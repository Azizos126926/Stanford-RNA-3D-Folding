from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class SequenceRecord:
    target_id: str
    sequence: str


class DictDataset:
    """Thin adapter that mirrors the notebook's Protenix input JSON format.

    The actual runtime inheritance from `InferenceDataset` is delayed until Protenix
    is installed. This keeps imports cheap and lets the rest of the project remain testable.
    """

    def __init__(self, seq_list: list[str], dump_dir: str, id_list: list[str] | None = None, use_msa: bool = False) -> None:
        self.dump_dir = dump_dir
        self.use_msa = use_msa
        if id_list is None:
            id_list = ["query"] * len(seq_list)
        self.inputs = [self._build_input(target_id=i, seq=seq) for i, seq in zip(id_list, seq_list, strict=True)]

    @staticmethod
    def _build_input(target_id: str, seq: str) -> dict[str, Any]:
        return {
            "sequences": [{"rnaSequence": {"sequence": seq, "count": 1}}],
            "name": target_id,
        }

    def __len__(self) -> int:
        return len(self.inputs)
