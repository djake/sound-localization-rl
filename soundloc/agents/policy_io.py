"""The saved-policy file: policy.npz in the run folder (spec learning_agents.md §6, R2).

It holds the Q table at full precision (the pilots rounded to two decimals, which moved one
seed's re-scored return by 8.6 points) and a JSON description of the agent that learned it.
"""
import json
import platform
from pathlib import Path

import numpy as np


def save_policy(path: Path, *, q: np.ndarray, meta: dict) -> None:
    meta = meta | {"versions": {"python": platform.python_version(), "numpy": np.__version__}}
    np.savez(path, q=q, meta_json=json.dumps(meta))


def load_policy(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as contents:
        q = contents["q"]
        meta = json.loads(str(contents["meta_json"]))
    if q.dtype != np.float64 or q.ndim != 2:
        raise ValueError(f"{path}: q must be a 2-D float64 array, got {q.dtype} with shape {q.shape}")
    return q, meta
