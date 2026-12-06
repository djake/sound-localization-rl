"""AT5: the echo-free table matches the raw KEMAR head data.

The echo-free table was built by simulating the KEMAR head in a room with no reflections. This
test skips the simulation: it plays bursts of white noise straight through KEMAR's measured ear
responses, at the measured direction nearest each grid direction, and reads them with the same
estimators. If the head had been turned the wrong way, or the ears swapped, the two would
disagree.

Slow, and run only on request (uv run pytest -m slow): it needs pyroomacoustics and the KEMAR
data (uv sync --extra acoustics), which downloads about 125 MB the first time.

The onset detector and ITD estimator are imported from the spike that built the tables
(spikes/head_ild_pilot/common.py), so this checks the tables against the exact code that made
them. This is the only place project code uses spike code (spec acoustic_table.md §3).
"""
import importlib.util

import numpy as np
import pytest
from scipy.signal import fftconvolve

from soundloc.table import TABLES_DIR, load_named_table

pytestmark = pytest.mark.slow

ONE_SAMPLE_US = 1e6 / 48_000
ILD_WINDOW_SAMPLES = 2400          # 50 ms at 48 kHz (spec §4.4)
BURSTS_PER_DIRECTION = 40


def load_spike_estimator():
    """The spike's common.py, loaded under its own name so it can't clash with anything else."""
    pytest.importorskip("pyroomacoustics", reason="needs the acoustics extra: uv sync --extra acoustics")
    path = TABLES_DIR.parents[1] / "head_ild_pilot" / "common.py"
    spec = importlib.util.spec_from_file_location("head_ild_pilot_common", path)
    spike = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(spike)
    return spike


def raw_kemar_readings(spike):
    """The median (ITD, 50 ms ILD) for each of the 40 directions relative to the nose, from the
    raw KEMAR responses."""
    from pyroomacoustics.directivities import MeasuredDirectivityFile

    # The standard download path (spec §4.12). The spike set PYROOMACOUSTICS_DATA_PATH on import,
    # so the file goes into .cache/ rather than into the installed package.
    kemar = MeasuredDirectivityFile(path="mit_kemar_normal_pinna.sofa", fs=48_000, interp_order=None)
    azimuth, colatitude = (np.asarray(angles) for angles in kemar.source_locs[:2])
    measured_directions = np.stack(
        [np.sin(colatitude) * np.cos(azimuth), np.sin(colatitude) * np.sin(azimuth), np.cos(colatitude)], axis=1,
    )

    rng = np.random.default_rng(5)
    itd_us, ild_db = np.zeros(40), np.zeros(40)
    for relative_idx in range(40):
        angle = np.deg2rad(relative_idx * 9)
        nearest = int(np.argmax(measured_directions @ np.array([np.cos(angle), np.sin(angle), 0.0])))
        left_response, right_response = kemar.impulse_responses[nearest]

        itd_readings, ild_readings = [], []
        for _ in range(BURSTS_PER_DIRECTION):
            burst = rng.standard_normal(spike.BURST)
            left, right = fftconvolve(burst, left_response), fftconvolve(burst, right_response)
            itd_readings.append(spike.estimate(left, right)[0])
            # The 50 ms ILD as spikes/ild_window defined it: energy in [onset, onset + 50 ms).
            onset = spike.detect_onset(left, right)
            window = slice(onset, onset + ILD_WINDOW_SAMPLES)
            ild_readings.append(10 * np.log10(np.sum(left[window] ** 2) / np.sum(right[window] ** 2)))
        itd_us[relative_idx] = np.median(itd_readings)
        ild_db[relative_idx] = np.median(ild_readings)
    return itd_us, ild_db


def test_at5_echo_free_table_matches_raw_kemar():
    spike = load_spike_estimator()
    raw_itd_us, raw_ild_db = raw_kemar_readings(spike)

    echo_free = load_named_table("echofree__white50__kemar")
    headings, sources = np.meshgrid(range(40), range(40), indexing="ij")
    relative = (sources - headings) % 40
    itd_error = np.abs(np.median(echo_free.itd_us, axis=2) - raw_itd_us[relative])
    ild_error = np.abs(np.median(echo_free.ild_db, axis=2) - raw_ild_db[relative])

    print(f"\nAT5: largest ITD difference {itd_error.max():.2f} µs (limit {ONE_SAMPLE_US:.1f}), "
          f"largest ILD difference {ild_error.max():.3f} dB (limit 0.5)")
    assert itd_error.max() <= ONE_SAMPLE_US
    assert ild_error.max() <= 0.5
