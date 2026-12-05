"""Shared setup for the OQ22 + HO4 spike (2026-12-05). Throwaway spike code.

Part A (OQ22): one-reading front/back test with the 50 ms ILD window, from the existing
  tables (.cache/head_ild_pilot/table_*.npz for ITD and 5 ms ILD; .cache/ild_window/ild_*.npz
  for the 50 ms ILD). Read-only.
Part B (HO4): an echoey held-out room, same geometry as the training rooms, built with the
  pilot's pipeline (KEMAR, 100 ms shortcut extended to 110 ms, max_order 30, section 4.4 onset
  and 5 ms ITD estimator), ILD at 5 ms (Hann) and 20/50/100 ms (rectangular) as the ILD window
  spike computed them.

The pilot's common.py is imported (read-only) for KEMAR, rooms, the estimator and the
per-cell generator. Run every script from the repo root, e.g.
    .venv/bin/python spikes/oq22_ho4/part_a_frontback.py
"""
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PILOT = REPO / "spikes" / "head_ild_pilot"
PILOT_CACHE = REPO / ".cache" / "head_ild_pilot"
WIN_CACHE = REPO / ".cache" / "ild_window"
WIN_SPIKE = REPO / "spikes" / "ild_window"
CACHE = REPO / ".cache" / "oq22_ho4"
RESULTS = HERE / "results"
CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(PILOT) not in sys.path:
    sys.path.append(str(PILOT))      # appended: our own scaffold/ wins over the pilot's

import numpy as np  # noqa: E402
import common as pc  # noqa: E402  (the pilot's common.py; it only reads its own cache)

N_DIR = pc.N_DIR
K = pc.K
FS = pc.FS
ECHO_FREE = "echo_free"
TRAIN_ROOMS = ["T1", "T2", "T3", "T4"]
PILOT_TABLES = pc.ALL_TABLES            # pilot order = per-cell seed index 0..7
HO4_SEED_INDEX = len(PILOT_TABLES)      # 8: a fresh spawn key for HO4's bursts

# Materials no T1-T4 / HO1-HO3 room uses (spec 4.2). Filled in from results/room_search_ho4.json
# (room_search_ho4.py) and confirmed with measure_rt60.py.
HO4_MATERIALS = None
try:
    HO4_MATERIALS = json.load(open(RESULTS / "ho4_choice.json"))["materials"]
except FileNotFoundError:
    pass
if HO4_MATERIALS is not None:
    pc.ROOMS["HO4"] = dict(kind="heldout", size=pc.BASE_SIZE, head=pc.BASE_HEAD, key="ho4",
                           materials=HO4_MATERIALS)

USED_MATERIALS = sorted({m for k, v in pc.ROOMS.items() if k != "HO4" for m in v["materials"].values()})

WIN110 = int(0.110 * FS)     # 5280 samples stored (spec: 110 ms)


def pilot_table(name):
    d = np.load(PILOT_CACHE / f"table_{name}.npz")
    return d["itd_us"], d["ild_db"]


def win_ild(name, wkey="w50"):
    return np.load(WIN_CACHE / f"ild_{name}.npz")[f"ild_{wkey}"]


def ho4_path():
    return CACHE / "table_HO4.npz"


def load_itd(name):
    if name == "HO4":
        return np.load(ho4_path())["itd_us"]
    return pilot_table(name)[0]


def load_ild(name, wkey):
    """wkey 'w5' = 5 ms Hann (stored ild_db); 'w20'/'w50'/'w100' = rectangular windows."""
    if name == "HO4":
        d = np.load(ho4_path())
        return d["ild_db"] if wkey == "w5" else d[f"ild_{wkey}"]
    if wkey == "w5":
        return pilot_table(name)[1]
    return win_ild(name, wkey)


# 50 ms settings from the ILD window spike (spec 4.4): edge 1.0 dB, ratio 0.025 dB/us.
# 5 ms baseline: the pilot's 2.0 dB and 0.04 dB/us.
SETTINGS = {"w5": (2.0, 0.04), "w50": (1.0, 0.025)}
