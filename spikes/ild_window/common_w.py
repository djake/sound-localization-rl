"""Shared setup for the ILD-window spike (2026-12-05). Throwaway spike code.

Question: does a longer loudness (ILD) window, with timing (ITD) kept on the 5 ms early
window, make some training rooms harder? No tables are rebuilt: the new ILDs are computed
from the head responses stored in .cache/head_ild_pilot/table_<room>.npz (read-only here).

Window definition (same for every room):
  onset   = the pilot's detector (first sample where the combined 0.5 ms level of both ears
            reaches 10% of its maximum in the first 100 ms, minus 0.5 ms), per burst.
  ILD_W   = 10 log10(E_left / E_right), E = energy of the received signal in the
            RECTANGULAR window [onset, onset + W), all frequencies, W in {20, 50, 100} ms.
  The 5 ms baseline is the stored ild_db (5 ms Hann, unchanged); it is recomputed here only
  to prove the pipeline reproduces the pilot. ITD is always the stored itd_us, unchanged.
Bursts: the pilot's per-cell generator (seed 138, spawn key (table index, heading, source)),
200 bursts of 50 ms white noise per cell. Reading k therefore uses the SAME burst as the
stored itd_us[..., k] and ild_db[..., k], so ITD and ILD stay paired per burst.
"""
import json
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PILOT = REPO / "spikes" / "head_ild_pilot"
PILOT_CACHE = REPO / ".cache" / "head_ild_pilot"
CACHE = REPO / ".cache" / "ild_window"
RESULTS = HERE / "results"
CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

# ---- copied from spikes/head_ild_pilot/common.py (unchanged values)
FS = 48_000
N_DIR = 40
STEP_DEG = 9.0
BURST = int(0.05 * FS)        # 2400
WIN = int(0.10 * FS)          # 4800 samples of stored response (from emission)
K = 200
BUILD_SEED = 138
ENV_N = 24
WIN5_N = int(0.005 * FS)      # 240
TRAIN_ROOMS = ["T1", "T2", "T3", "T4"]
HELDOUT_ROOMS = ["H1", "H2", "H3"]
ECHO_FREE = "echo_free"
ALL_TABLES = [ECHO_FREE, "T1", "T2", "T3", "T4", "H1", "H2", "H3"]   # pilot order = seed index
EVAL_ROOMS = TRAIN_ROOMS + HELDOUT_ROOMS + [ECHO_FREE]

WINDOWS_MS = [20, 50, 100]
WIN_KEYS = ["w5", "w20", "w50", "w100"]       # w5 = stored pilot ild_db (5 ms Hann)


def hann_periodic(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)   # == scipy hann(n, sym=False)


HANN5 = hann_periodic(WIN5_N)


def cell_rng(name_idx, h, s):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        entropy=BUILD_SEED, spawn_key=(name_idx, h, s))))


def pilot_table_path(name):
    return PILOT_CACHE / f"table_{name}.npz"


def window_path(name):
    return CACHE / f"ild_{name}.npz"


def load_pilot(name):
    d = np.load(pilot_table_path(name))
    return d["itd_us"], d["ild_db"]


def load_ild(name, wkey):
    """ILD table (40, 40, K) float32 for one window key."""
    if wkey == "w5":
        return np.load(pilot_table_path(name))["ild_db"]
    return np.load(window_path(name))[f"ild_{wkey}"]


def rt60():
    """Measured RT60 (mean of 500 Hz-4 kHz octave T30s) from the pilot's results/rooms.json."""
    d = json.load(open(PILOT / "results" / "rooms.json"))
    out = {k: v["rt60_500_4k_s"] for k, v in d.items() if isinstance(v, dict) and "rt60_500_4k_s" in v}
    out[ECHO_FREE] = 0.0
    return out


def rt60_broadband():
    d = json.load(open(PILOT / "results" / "rooms.json"))
    out = {k: v["rt60_s"] for k, v in d.items() if isinstance(v, dict) and "rt60_s" in v}
    out[ECHO_FREE] = 0.0
    return out


def rel_idx(h, s):
    return (s - h) % N_DIR


def by_rel(cell_vals):
    """(40 heading, 40 source) -> (40 heading, 40 relative direction)."""
    h = np.arange(N_DIR)[:, None]
    r = np.arange(N_DIR)[None, :]
    return cell_vals[h, (h + r) % N_DIR]
