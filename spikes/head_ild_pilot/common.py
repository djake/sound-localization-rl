"""Shared setup for the head + ILD pilot (2026-12-04). Throwaway spike code.

Geometry, rooms, the KEMAR head, the 100 ms impulse-response shortcut, and the
early-sound estimator that returns ITD and ILD from the same window.

Sign convention (spec 4.1): ITD = t_right - t_left in microseconds, positive when
the source is on the LEFT. ILD = 10 log10(E_left / E_right) in dB, positive when
the left ear is louder. Azimuth counter-clockwise positive; turn left adds 1.

Run every script from the repo root, e.g.
    .venv/bin/python spikes/head_ild_pilot/build_tables.py
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CACHE = REPO / ".cache" / "head_ild_pilot"
RESULTS = HERE / "results"
CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

# Keep pyroomacoustics' SOFA files out of site-packages; the KEMAR file was copied
# into this folder from .cache/kemar_followup/sofa (nothing is downloaded).
os.environ.setdefault("PYROOMACOUSTICS_DATA_PATH", str(CACHE / "sofa"))
os.environ.setdefault("PRA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np  # noqa: E402
import pyroomacoustics as pra  # noqa: E402
from pyroomacoustics.directivities import MeasuredDirectivityFile, Rotation3D  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402
from scipy.signal.windows import hann  # noqa: E402

SOFA_PATH = CACHE / "sofa" / "mit_kemar_normal_pinna.sofa"

FS = 48_000
C = 343.0
DIST = 1.75
N_DIR = 40
STEP_DEG = 9.0
AZ = np.arange(N_DIR) * STEP_DEG
BURST = int(0.05 * FS)        # 2400 samples, 50 ms white noise
WIN = int(0.10 * FS)          # 4800 samples kept from emission (the 100 ms shortcut)
SAMPLE_US = 1e6 / FS          # 20.83 us
K = 200                       # readings per cell
BUILD_SEED = 138

# ---------------------------------------------------------------- rooms
BASE_SIZE = [6.0, 5.0, 3.0]
BASE_HEAD = [2.6, 2.2, 1.2]

def _m(floor, ceiling, x_walls, south, north=None):
    """x_walls: west (x = 0) and east (x = Lx); south y = 0, north y = Ly."""
    return dict(floor=floor, ceiling=ceiling, west=x_walls, east=x_walls, south=south,
                north=north or south)


# Chosen from results/room_search.json and results/room_hand.json (room_hand.py keys in
# brackets). Measured RT60 is in results/rooms.json (rooms_rt60.py).
ROOMS = {
    # ---- training rooms: R0's size and head position, 4 material sets
    "T1": dict(kind="train", size=BASE_SIZE, head=BASE_HEAD, key="t1a", materials=_m(
        "perforated_veneered_chipboard", "mineral_wool_50mm_40kgm3", "curtains_cotton_0.5",
        "chairs_upholstered_leather", "carpet_hairy")),
    "T2": dict(kind="train", size=BASE_SIZE, head=BASE_HEAD, key="t2b", materials=_m(
        "carpet_6mm_closed_cell_foam", "acoustical_plaster_25mm", "facing_brick", "curtains_velvet")),
    "T3": dict(kind="train", size=BASE_SIZE, head=BASE_HEAD, key="t3a", materials=_m(
        "carpet_6mm_closed_cell_foam", "cocos_fibre_roll_29mm", "carpet_hairy",
        "smooth_brickwork_10mm_pointing")),
    "T4": dict(kind="train", size=BASE_SIZE, head=BASE_HEAD, key="t4a", materials=_m(
        "carpet_thin", "felt_5mm", "smooth_brickwork_10mm_pointing", "chairs_unoccupied_plastic",
        "smooth_brickwork_10mm_pointing")),
    # ---- held-out rooms: no material used in training
    "H1": dict(kind="heldout", size=BASE_SIZE, head=BASE_HEAD, key="h1e", materials=_m(
        "audience_1_m2", "hanging_absorber_panels_2", "curtains_fabric", "curtains_densely_woven")),
    "H2": dict(kind="heldout", size=BASE_SIZE, head=BASE_HEAD, key="h2d", materials=_m(
        "carpet_rubber_5mm", "curtains_cotton_0.33", "blinds_open", "blinds_open")),
    # H3 also changes the room size and the head position (source 0.35 m from the south wall
    # at its closest, so echoes arrive earlier than in the 6 x 5 x 3 m rooms)
    "H3": dict(kind="heldout", size=[5.2, 4.4, 2.7], head=[2.4, 2.1, 1.3], key="h3b", materials=_m(
        "audience_floor", "curtains_glass_mat", "blinds_half_open", "curtains_cotton_0.33")),
}
TRAIN_ROOMS = [k for k, v in ROOMS.items() if v["kind"] == "train"]
HELDOUT_ROOMS = [k for k, v in ROOMS.items() if v["kind"] == "heldout"]
ECHO_FREE = "echo_free"
ALL_TABLES = [ECHO_FREE] + list(ROOMS)

EARLY_MAX_ORDER = 30   # generous: every image arriving within 100 ms has order < 30 here


def make_room(name, max_order):
    if name == ECHO_FREE:
        return pra.ShoeBox(BASE_SIZE, fs=FS, max_order=0, air_absorption=False)
    cfg = ROOMS[name]
    mats = pra.make_materials(**cfg["materials"])
    return pra.ShoeBox(cfg["size"], fs=FS, materials=mats, max_order=max_order,
                       air_absorption=False)


def head_pos(name):
    return np.array(BASE_HEAD if name == ECHO_FREE else ROOMS[name]["head"], dtype=float)


def src_pos(name, idx):
    a = np.deg2rad(AZ[idx % N_DIR])
    return head_pos(name) + DIST * np.array([np.cos(a), np.sin(a), 0.0])


def load_hrtf():
    return MeasuredDirectivityFile(path=str(SOFA_PATH), fs=FS, interp_order=None)


def early_head_rirs(name, heading_idx, hrtf, sources=None):
    """First WIN samples of the head responses for one heading: (n_src, 2, WIN) float32.

    The 100 ms shortcut (spikes/kemar_head_followup B): image sources whose direct
    travel time is >= WIN samples cannot touch the first WIN samples, so they are
    switched off (room.visibility) before the expensive compute_rir step.
    """
    sources = list(range(N_DIR)) if sources is None else list(sources)
    room = make_room(name, EARLY_MAX_ORDER)
    for s in sources:
        room.add_source(src_pos(name, s))
    hp = head_pos(name)
    rot = Rotation3D([AZ[heading_idx % N_DIR]], "z", degrees=True)
    room.add_microphone(hp, directivity=hrtf.get_mic_directivity("left", orientation=rot))
    room.add_microphone(hp, directivity=hrtf.get_mic_directivity("right", orientation=rot))
    n_images = 0
    if name != ECHO_FREE:
        room.image_source_model()
        for s, src in enumerate(room.sources):
            d = np.linalg.norm(src.images - hp[:, None], axis=0)
            late = np.floor(d / C * FS) >= WIN
            room.visibility[s][:, late] = False
            n_images += int((~late).sum())
    room.compute_rir()
    out = np.zeros((len(sources), 2, WIN), dtype=np.float32)
    for m in range(2):
        for s in range(len(sources)):
            r = room.rir[m][s][:WIN]
            out[s, m, : len(r)] = r
    return out, n_images


# ---------------------------------------------------------------- estimator
ENV_N = 24                       # 0.5 ms level meter and pre-roll
WIN_N = int(0.005 * FS)          # 5 ms window
HANN = hann(WIN_N, sym=False)
NFFT = 2 * WIN_N
FREQS = np.fft.rfftfreq(NFFT, 1 / FS)
BAND = (FREQS >= 200.0) & (FREQS <= 8000.0)
INTERP = 16
MAX_LAG_US = 1000.0
M_LAG = int(INTERP * FS * MAX_LAG_US * 1e-6)   # 768 upsampled steps
STEP_US = 1e6 / (INTERP * FS)                  # 1.302 us


def _level(x):
    c = np.cumsum(np.concatenate(([0.0], x * x)))
    e = c[1:].copy()
    e[ENV_N:] -= c[1:-ENV_N]
    return np.sqrt(np.maximum(e, 0) / ENV_N)


def detect_onset(x_l, x_r, frac=0.1):
    """First sample where the combined short-time level of both ears reaches frac of its
    maximum, minus 0.5 ms (the recommended detector, kemar_head_followup C4)."""
    e_l, e_r = _level(x_l), _level(x_r)
    comb = np.sqrt(e_l ** 2 + e_r ** 2)
    return max(0, int(np.argmax(comb >= frac * comb.max())) - ENV_N)


def estimate(x_l, x_r):
    """(itd_us, ild_db, ild_band_db) from ONE early-sound window.

    Window: detected onset, 5 ms, Hann. ITD: GCC-PHAT, PHAT spectrum zeroed outside
    200 Hz - 8 kHz, 16x upsampled, lag +/-1 ms, largest positive peak. ILD (the draft
    (a) cue): 10 log10 of left over right energy of the same Hann-windowed 5 ms, all
    frequencies. ild_band_db: the same restricted to 200 Hz - 8 kHz (a variant).
    """
    st = detect_onset(x_l, x_r)
    a, b = x_l[st: st + WIN_N], x_r[st: st + WIN_N]
    if len(a) < WIN_N:
        a, b = np.pad(a, (0, WIN_N - len(a))), np.pad(b, (0, WIN_N - len(b)))
    a, b = a * HANN, b * HANN
    A, B = np.fft.rfft(a, NFFT), np.fft.rfft(b, NFFT)
    X = B * np.conj(A)
    X = np.where(BAND, X / (np.abs(X) + 1e-12), 0)
    cc = np.fft.irfft(X, INTERP * NFFT)
    seg = np.concatenate((cc[-M_LAG:], cc[: M_LAG + 1]))
    itd = (int(np.argmax(seg)) - M_LAG) * STEP_US
    el, er = float(np.dot(a, a)), float(np.dot(b, b))
    ild = 10 * np.log10((el + 1e-30) / (er + 1e-30))
    pa, pb = np.abs(A[BAND]) ** 2, np.abs(B[BAND]) ** 2
    ild_band = 10 * np.log10((pa.sum() + 1e-30) / (pb.sum() + 1e-30))
    return itd, ild, ild_band


def cell_rng(name_idx, h, s):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        entropy=BUILD_SEED, spawn_key=(name_idx, h, s))))


def cell_readings(rir_lr, rng, k=K):
    """K readings for one cell from its (2, WIN) early responses: (k, 3) float32."""
    h_l = np.asarray(rir_lr[0], dtype=np.float64)
    h_r = np.asarray(rir_lr[1], dtype=np.float64)
    out = np.zeros((k, 3), dtype=np.float32)
    for i in range(k):
        burst = rng.standard_normal(BURST)
        x_l = fftconvolve(burst, h_l)[:WIN]
        x_r = fftconvolve(burst, h_r)[:WIN]
        out[i] = estimate(x_l, x_r)
    return out


def table_path(name):
    return CACHE / f"table_{name}.npz"


def load_table(name):
    d = np.load(table_path(name))
    return d["itd_us"], d["ild_db"], d["ild_band_db"]


def rel_idx(h, s):
    return (s - h) % N_DIR
