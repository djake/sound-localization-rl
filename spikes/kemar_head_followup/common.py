"""Shared setup for the KEMAR head follow-up spike (2026-11-17).

Same geometry as spikes/kemar_head and spikes/reverb_itd: 6 x 5 x 3 m room,
head at (2.6, 2.2, 1.2) m, source 1.75 m away at head height, 40 directions
9 degrees apart, 48 kHz, 50 ms white-noise bursts.

Sign convention (spec 4.1): ITD = t_right - t_left, in microseconds,
positive when the source is on the listener's LEFT. Azimuth is
counter-clockwise positive.

Run every script from the repo root, e.g.
    .venv/bin/python spikes/kemar_head_followup/a_rotation.py
"""
import os
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / ".cache" / "kemar_followup"
OUT = Path(__file__).resolve().parent
CACHE.mkdir(parents=True, exist_ok=True)

# pyroomacoustics downloads SOFA files into its own install folder unless told
# otherwise. Keep them in our cache. One thread per process so that timings
# mean "one core" and worker processes do not fight over cores.
os.environ.setdefault("PYROOMACOUSTICS_DATA_PATH", str(CACHE / "sofa"))
os.environ.setdefault("PRA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np  # noqa: E402
import pyroomacoustics as pra  # noqa: E402
from pyroomacoustics.directivities import MeasuredDirectivityFile, Rotation3D  # noqa: E402

FS = 48_000
C = 343.0
ROOM = [6.0, 5.0, 3.0]
HEAD = np.array([2.6, 2.2, 1.2])
DIST = 1.75
N_DIR = 40
STEP_DEG = 9.0
AZ = np.arange(N_DIR) * STEP_DEG
B = 0.18  # point-mic spacing, m
BURST = int(0.05 * FS)  # 2400 samples
WIN = int(0.10 * FS)  # 4800 samples, "full window" counted from emission
SAMPLE_US = 1e6 / FS  # 20.83 us
LAG_HEAD_US = 1000.0
LAG_POINTS_US = B / C * 1e6  # 524.8 us
RT60_TARGET = 0.4
FDL2 = pra.constants.get("frac_delay_length") // 2  # 40 samples, pyroomacoustics' fixed delay


def kemar_reader(path, fs):
    """file_reader_callback: MIT KEMAR (normal pinna) from the slab package.

    Copied from spikes/kemar_head/spike_kemar.py.
    """
    sys.modules.setdefault("sounddevice", types.ModuleType("sounddevice"))
    import slab
    from math import gcd
    from scipy.signal import resample_poly

    h = slab.HRTF.kemar()
    ir = np.stack([np.asarray(f.data).T for f in h.data])  # (n_src, 2, taps)
    fs_file = int(h.samplerate)
    g = gcd(fs, fs_file)
    ir = resample_poly(ir, fs // g, fs_file // g, axis=-1)
    src = np.asarray(h.sources.vertical_polar)  # az deg (ccw), el deg, dist m
    src_sph = np.stack([np.deg2rad(src[:, 0]), np.deg2rad(90 - src[:, 1]), src[:, 2]])
    rec = np.array([[0, 0], [0.0875, -0.0875], [0, 0]], dtype=float)
    return ir, fs, src_sph, rec, None, ["left", "right"]


def load_hrtf(source="slab"):
    """source = 'slab' (bundled copy of KEMAR) or 'sofa' (pyroomacoustics download)."""
    if source == "slab":
        return MeasuredDirectivityFile(path="kemar", fs=FS, interp_order=None,
                                       file_reader_callback=kemar_reader)
    return MeasuredDirectivityFile(path="mit_kemar_normal_pinna.sofa", fs=FS, interp_order=None)


def gcc_phat(x_l, x_r, fs=FS, max_tau_us=LAG_HEAD_US, interp=16):
    """t_right - t_left in MICROSECONDS; largest positive peak (spec 4.4).

    Same method as the first head spike: GCC-PHAT, 16x upsampled correlation
    (1.3 us steps), no parabola step.
    """
    n = len(x_l) + len(x_r)
    spec = np.fft.rfft(x_r, n=n) * np.conj(np.fft.rfft(x_l, n=n))
    spec /= np.abs(spec) + 1e-12
    cc = np.fft.irfft(spec, n=interp * n)
    m = int(interp * fs * max_tau_us * 1e-6)
    cc = np.concatenate((cc[-m:], cc[: m + 1]))
    return (int(np.argmax(cc)) - m) / (interp * fs) * 1e6


def src_pos(idx):
    a = np.deg2rad(AZ[idx % N_DIR])
    return HEAD + DIST * np.array([np.cos(a), np.sin(a), 0.0])


def point_mic_positions(heading_idx):
    """(3, 2) array: left mic, right mic (acoustic_table.md step 3)."""
    yaw = np.deg2rad(AZ[heading_idx % N_DIR])
    left = np.array([-np.sin(yaw), np.cos(yaw), 0.0]) * (B / 2)
    return np.stack([HEAD + left, HEAD - left], axis=1)


def make_room(rt60):
    if rt60 == 0:
        return pra.ShoeBox(ROOM, fs=FS, max_order=0, air_absorption=False)
    e, mo = pra.inverse_sabine(rt60, ROOM)
    return pra.ShoeBox(ROOM, fs=FS, materials=pra.Material(e), max_order=mo)


def build_room(model, rt60, heading_idx=0, sources=None, hrtf=None):
    """model = 'points' or 'head'. sources = iterable of source grid indices (default all 40)."""
    room = make_room(rt60)
    for s in (range(N_DIR) if sources is None else sources):
        room.add_source(src_pos(s))
    if model == "points":
        room.add_microphone_array(point_mic_positions(heading_idx))
    else:
        rot = Rotation3D([AZ[heading_idx % N_DIR]], "z", degrees=True)
        room.add_microphone(HEAD, directivity=hrtf.get_mic_directivity("left", orientation=rot))
        room.add_microphone(HEAD, directivity=hrtf.get_mic_directivity("right", orientation=rot))
    return room


def rirs_as_array(room, n=None):
    """(n_src, 2, n) float32, zero-padded/truncated to n samples (default: longest)."""
    n_src = len(room.rir[0])
    if n is None:
        n = max(len(room.rir[m][s]) for m in range(2) for s in range(n_src))
    out = np.zeros((n_src, 2, n), dtype=np.float32)
    for m in range(2):
        for s in range(n_src):
            r = room.rir[m][s][:n]
            out[s, m, : len(r)] = r
    return out
