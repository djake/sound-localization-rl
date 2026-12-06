"""The room tables: loading them, checking them, and reading from them.

Each room has one table of readings, built once by the spikes and committed in
spikes/shared_tables/tables/ (spec §4.4, D50, D55). For every head heading and source position it
holds K readings, each from a different burst of white noise. The environment draws one of them
at each step, and adds the internal noise itself.

A RoomTable implements the AcousticFrontEnd protocol in soundloc/environment.py.
"""
import functools
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from soundloc.environment import DirectionIdx, Reading
from soundloc.grid import N_DIRECTIONS

TABLES_DIR = Path(__file__).resolve().parents[1] / "spikes" / "shared_tables" / "tables"
SCHEMA_VERSION = 2
# The keys every table's metadata must have (spec interfaces.md §3).
REQUIRED_META_KEYS = (
    "schema_version", "table_id", "config", "estimators", "rt60_measured_s", "rt60_by_octave_s",
    "max_lag_us", "versions", "source", "created_utc",
)

type ReadingArray = np.typing.NDArray[np.float32]


@dataclass(frozen=True, eq=False)
class RoomTable:
    """One room's readings, indexed [heading_idx][source_idx][k]. Load with load_table."""
    table_id: str
    # ITD in microseconds and ILD in decibels, both positive when the source is on the left. The
    # same k is the same burst in both arrays, so a reading's two cues always belong together.
    itd_us: ReadingArray
    ild_db: ReadingArray
    meta: dict = field(repr=False)
    # The SHA-256 of the file, so runs can record exactly which tables they used.
    sha256: str

    @property
    def n_directions(self) -> int:
        return self.itd_us.shape[0]

    @property
    def readings_per_cell(self) -> int:
        return self.itd_us.shape[2]

    def reading(self, *, heading_idx: DirectionIdx, source_idx: DirectionIdx, burst_choice: float) -> Reading:
        """Stored reading number floor(burst_choice · K) for this heading and source."""
        # numpy would quietly accept -1 as "the last one", so the indices are checked here.
        if not (0 <= heading_idx < self.n_directions and 0 <= source_idx < self.n_directions):
            raise ValueError(f"heading_idx and source_idx must be in 0 … {self.n_directions - 1}")
        if not 0 <= burst_choice < 1:
            raise ValueError(f"burst_choice must be in [0, 1), got {burst_choice}")
        k = math.floor(burst_choice * self.readings_per_cell)
        return (float(self.itd_us[heading_idx, source_idx, k]), float(self.ild_db[heading_idx, source_idx, k]))


def load_table(path: Path) -> RoomTable:
    """Load a table file and check it against the format in spec interfaces.md §3.

    Raises ValueError, saying what is wrong, if anything is missing or the wrong shape or type.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as contents:
        missing = {"itd_us", "ild_db", "meta_json"} - set(contents.files)
        if missing:
            raise ValueError(f"{path.name} is missing {sorted(missing)}")
        itd_us = contents["itd_us"]
        ild_db = contents["ild_db"]
        meta = json.loads(str(contents["meta_json"]))

    _check_readings(path.name, itd_us=itd_us, ild_db=ild_db)
    _check_meta(path.name, meta)

    # Nothing should ever change a table once loaded.
    itd_us.setflags(write=False)
    ild_db.setflags(write=False)
    return RoomTable(
        table_id=meta["table_id"], itd_us=itd_us, ild_db=ild_db, meta=meta,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


@functools.cache
def load_named_table(table_id: str) -> RoomTable:
    """The committed table with this id, e.g. "t1__white50__kemar". Each table is loaded once per
    process and then shared, since experiments build many environments from the same rooms."""
    return load_table(TABLES_DIR / f"{table_id}.npz")


def _check_readings(name: str, *, itd_us: np.ndarray, ild_db: np.ndarray) -> None:
    for cue, values in (("itd_us", itd_us), ("ild_db", ild_db)):
        if values.dtype != np.float32:
            raise ValueError(f"{name}: {cue} must be float32, got {values.dtype}")
        if values.ndim != 3 or values.shape[:2] != (N_DIRECTIONS, N_DIRECTIONS):
            raise ValueError(f"{name}: {cue} must have shape ({N_DIRECTIONS}, {N_DIRECTIONS}, K), got {values.shape}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name}: {cue} has values that are not finite")
    if itd_us.shape != ild_db.shape:
        raise ValueError(f"{name}: itd_us {itd_us.shape} and ild_db {ild_db.shape} must have the same shape")


def _check_meta(name: str, meta: dict) -> None:
    missing = [key for key in REQUIRED_META_KEYS if key not in meta]
    if missing:
        raise ValueError(f"{name}: meta_json is missing {missing}")
    if meta["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"{name}: schema_version must be {SCHEMA_VERSION}, got {meta['schema_version']}")
