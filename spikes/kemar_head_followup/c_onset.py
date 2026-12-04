"""Part C, step 2: sweep the analysis window of the "early sound" ITD estimator.

Needs .cache/kemar_followup/early_{head,points}.npy (b_timing.py early) and
c_arrival.json (c_arrival.py).

For every cell (heading, source) and every burst, ITD is computed for many
estimator settings. A setting is (placement, window length, taper, band):

  placement  full     the first 100 ms from emission (what the point-mic builder does now)
             known    starts just before the earliest possible direct sound, placed from the
                      known emission time + geometric travel time (simulation only)
             det<f>   starts at an onset DETECTED in the two signals, minus 0.5 ms of pre-roll
                      (the level meter lags the signal). Two detectors (--detector):
                        sum     (default) the first sample where the COMBINED short-time level of
                                both channels (RMS over the last 0.5 ms) reaches a fraction f of its
                                maximum in the 100 ms recording
                        either  the first sample where EITHER channel's short-time level reaches a
                                fraction f of THAT channel's own maximum. Fails with mic noise: the
                                shadowed far ear's own maximum is so low that its noise crosses it.
  length     1 ... 50 ms after the start
  taper      hard (plain cut) or Hann (smooth fade in and out)
  band       all, 200 Hz-20 kHz, or 200 Hz-8 kHz: the PHAT-weighted cross-spectrum is set to
             zero outside the band before the inverse FFT
GCC-PHAT, 16x upsampled correlation, largest positive peak. Two lag limits, +/-1000 us and
+/-525 us (= b/c), are read from the same correlation.

Usage:
  c_onset.py <head|points> [--room reverb|echo-free] [--bursts 20] [--snr DB]
             [--headings 0,10,...] [--tag NAME] [--workers 4]
  --room echo-free builds max_order=0 responses (heading 0 only: Part A showed the echo-free
  readings depend only on the relative direction).
Writes .cache/kemar_followup/c_readings_<model>_<room>[_<tag>].npz (ITD in 1/16-sample steps).
"""
import argparse
import json
import time
from multiprocessing import get_context

from scipy.signal import fftconvolve
from scipy.signal.windows import hann

from common import *  # noqa: F401,F403

LENGTHS_MS = [1, 2, 3, 5, 8, 10, 15, 20, 30, 50]
THRESHOLDS = [0.1, 0.25, 0.5]
PLACEMENTS = ["known"] + [f"det{f}" for f in THRESHOLDS]
TAPERS = ["hard", "hann"]
BANDS = {"all": None, "200-20k": (200.0, 20000.0), "200-8k": (200.0, 8000.0)}
LAGS_US = [LAG_HEAD_US, LAG_POINTS_US]
ENV_N = 24  # 0.5 ms level meter, also the pre-roll
INTERP = 16
SEED = 138


def setting_list():
    out = [("full", 100, t, b) for t in TAPERS for b in BANDS]
    out += [(p, L, t, b) for p in PLACEMENTS for L in LENGTHS_MS for t in TAPERS for b in BANDS]
    return out


SETTINGS = setting_list()
SET_INDEX = {s: i for i, s in enumerate(SETTINGS)}


def gcc_steps_all_bands(x_l, x_r):
    """ITD in 1/16-sample steps, shape (n_bands, n_lags)."""
    n = len(x_l) + len(x_r)
    X = np.fft.rfft(x_r, n=n) * np.conj(np.fft.rfft(x_l, n=n))
    X /= np.abs(X) + 1e-12
    f = np.fft.rfftfreq(n, 1 / FS)
    out = np.zeros((len(BANDS), len(LAGS_US)), dtype=np.int16)
    for bi, band in enumerate(BANDS.values()):
        Y = X if band is None else np.where((f >= band[0]) & (f <= band[1]), X, 0)
        cc = np.fft.irfft(Y, n=INTERP * n)
        for li, lag in enumerate(LAGS_US):
            m = min(int(INTERP * FS * lag * 1e-6), INTERP * n // 2 - 1)
            seg = np.concatenate((cc[-m:], cc[: m + 1]))
            out[bi, li] = int(np.argmax(seg)) - m
    return out


def level(x):
    """Short-time RMS over the last ENV_N samples (causal)."""
    c = np.cumsum(np.concatenate(([0.0], x * x)))
    e = c[1:].copy()
    e[ENV_N:] -= c[1:-ENV_N]
    return np.sqrt(np.maximum(e, 0) / ENV_N)


DETECTOR = "sum"  # set from the command line


def detect_onset(x_l, x_r, frac):
    e_l, e_r = level(x_l), level(x_r)
    if DETECTOR == "either":
        hit = (e_l >= frac * e_l.max()) | (e_r >= frac * e_r.max())
    else:
        comb = np.sqrt(e_l ** 2 + e_r ** 2)
        hit = comb >= frac * comb.max()
    return max(0, int(np.argmax(hit)) - ENV_N)


def _one_burst(x_l, x_r, known_start):
    """All settings for one burst: (n_settings, n_lags) int16, plus detected starts."""
    res = np.zeros((len(SETTINGS), len(LAGS_US)), dtype=np.int16)
    nb = len(BANDS)
    i = 0
    for t in TAPERS:  # full window
        w = np.ones(WIN) if t == "hard" else hann(WIN, sym=False)
        res[i: i + nb] = gcc_steps_all_bands(x_l * w, x_r * w)
        i += nb
    starts = [known_start] + [detect_onset(x_l, x_r, f) for f in THRESHOLDS]
    for st in starts:
        for L in LENGTHS_MS:
            n = int(L * FS / 1000)
            a, b = x_l[st: st + n], x_r[st: st + n]
            if len(a) < n:  # window runs past the recording: zero-pad
                a, b = np.pad(a, (0, n - len(a))), np.pad(b, (0, n - len(b)))
            for t in TAPERS:
                w = np.ones(n) if t == "hard" else hann(n, sym=False)
                res[i: i + nb] = gcc_steps_all_bands(a * w, b * w)
                i += nb
    return res, starts[1:]


def _heading(args):
    global DETECTOR
    model, room_kind, h, n_bursts, snr_db, known_start, DETECTOR = args
    if room_kind == "reverb":
        rirs = np.load(CACHE / f"early_{model}.npy", mmap_mode="r")[h]
    else:
        hrtf = load_hrtf("slab") if model == "head" else None
        room = build_room(model, 0, h, hrtf=hrtf)
        room.compute_rir()
        rirs = rirs_as_array(room, WIN)
    itd = np.zeros((N_DIR, n_bursts, len(SETTINGS), len(LAGS_US)), dtype=np.int16)
    onsets = np.zeros((N_DIR, n_bursts, len(THRESHOLDS)), dtype=np.int16)
    for s in range(N_DIR):
        h_l = np.asarray(rirs[s, 0], dtype=np.float64)
        h_r = np.asarray(rirs[s, 1], dtype=np.float64)
        # one generator per cell, so any subset / order / worker count gives the same bursts
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
            entropy=SEED, spawn_key=(0 if model == "head" else 1, h, s))))
        for k in range(n_bursts):
            burst = rng.standard_normal(BURST)
            x_l = fftconvolve(burst, h_l)[:WIN]
            x_r = fftconvolve(burst, h_r)[:WIN]
            if snr_db is not None:
                p = 0.5 * (np.mean(x_l ** 2) + np.mean(x_r ** 2))
                sd = np.sqrt(p / 10 ** (snr_db / 10))
                x_l = x_l + sd * rng.standard_normal(WIN)
                x_r = x_r + sd * rng.standard_normal(WIN)
            itd[s, k], onsets[s, k] = _one_burst(x_l, x_r, known_start)
    return h, itd, onsets


def readings_path(model, room_kind, tag=None):
    return CACHE / (f"c_readings_{model}_{room_kind}" + (f"_{tag}" if tag else "") + ".npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["head", "points"])
    ap.add_argument("--room", choices=["reverb", "echo-free"], default="reverb")
    ap.add_argument("--bursts", type=int, default=20)
    ap.add_argument("--snr", type=float, default=None)
    ap.add_argument("--headings", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--detector", choices=["sum", "either"], default="sum")
    a = ap.parse_args()
    if a.headings is not None:
        headings = [int(x) for x in a.headings.split(",")]
    else:
        headings = list(range(N_DIR)) if a.room == "reverb" else [0]
    known_start = json.load(open(OUT / "c_arrival.json"))["known_start_sample"][a.model]
    t0 = time.perf_counter()
    itd = np.zeros((len(headings), N_DIR, a.bursts, len(SETTINGS), len(LAGS_US)), dtype=np.int16)
    onsets = np.zeros((len(headings), N_DIR, a.bursts, len(THRESHOLDS)), dtype=np.int16)
    done_mask = np.zeros(len(headings), dtype=bool)
    path = readings_path(a.model, a.room, a.tag)

    def save():
        np.savez_compressed(
            path, itd_steps=itd, onsets=onsets, headings=np.array(headings), done=done_mask,
            settings=np.array(["|".join(map(str, s)) for s in SETTINGS]),
            lags_us=np.array(LAGS_US), step_us=1e6 / (INTERP * FS), known_start=known_start,
            snr_db=np.nan if a.snr is None else a.snr, detector=a.detector, wall_s=time.perf_counter() - t0)

    jobs = [(a.model, a.room, h, a.bursts, a.snr, known_start, a.detector) for h in headings]
    with get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        for done, (h, r, o) in enumerate(pool.imap_unordered(_heading, jobs), 1):
            j = headings.index(h)
            itd[j], onsets[j], done_mask[j] = r, o, True
            print(f"heading {h} done ({done}/{len(headings)}, {time.perf_counter() - t0:.0f} s)", flush=True)
            if done % 8 == 0:
                save()  # partial results
    save()
    print("wrote", path, f"{time.perf_counter() - t0:.0f} s")
