from __future__ import annotations

import os
import random

import numpy as np

try:  # pragma: no cover - optional runtime
    import torch
except Exception:  # pragma: no cover - optional runtime
    torch = None


def seed_everything(seed: int = 3407) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch is None:
        return

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.enabled = True
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
