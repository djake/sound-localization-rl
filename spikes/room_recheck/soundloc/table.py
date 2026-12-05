"""Table loader and table front end (spec/components/acoustic_table.md section 3)."""
import hashlib
import json
from dataclasses import dataclass

import numpy as np

META_KEYS = ("schema_version", "table_id", "config", "rt60_measured_s", "max_lag_us", "versions", "created_utc")


@dataclass(frozen=True)
class Table:
    itd_us: np.ndarray
    meta: dict
    sha256: str

    def reading_us(self, heading_idx, source_idx, u):
        cell = self.itd_us[heading_idx, source_idx]
        return float(cell[int(u * len(cell))])


def load_table(path):
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    try:
        with np.load(path, allow_pickle=False) as z:
            entries = {k: z[k] for k in z.files}
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{path}: cannot be read as an .npz without pickle: {e}") from e
    for key in ("itd_us", "meta_json"):
        if key not in entries:
            raise ValueError(f"{path}: missing entry '{key}'")
    itd = entries["itd_us"]
    if itd.dtype != np.float32:
        raise ValueError(f"{path}: itd_us must be float32, got {itd.dtype}")
    if itd.ndim != 3 or itd.shape[0] != itd.shape[1] or itd.shape[2] < 1:
        raise ValueError(f"{path}: itd_us must have shape (n, n, K), got {itd.shape}")
    if not np.all(np.isfinite(itd)):
        raise ValueError(f"{path}: itd_us has non-finite values")
    mj = entries["meta_json"]
    if mj.shape != () or mj.dtype.kind != "U":
        raise ValueError(f"{path}: meta_json must be one string")
    try:
        meta = json.loads(str(mj))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: meta_json is not valid JSON: {e}") from e
    for key in META_KEYS:
        if key not in meta:
            raise ValueError(f"{path}: meta_json is missing '{key}'")
    if meta["schema_version"] != 1:
        raise ValueError(f"{path}: schema_version {meta['schema_version']!r} is not supported (expected 1)")
    cfg = meta["config"]
    n, K = cfg["grid"]["n_directions"], cfg["build"]["readings_per_cell"]
    if itd.shape != (n, n, K):
        raise ValueError(f"{path}: itd_us shape {itd.shape} does not match the config ({n}, {n}, {K})")
    itd.setflags(write=False)
    return Table(itd, meta, sha)
