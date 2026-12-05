"""Part B: how long does the impulse-response step take on this laptop?

Usage (from the repo root):
    b_timing.py full  <model> <n_workers> <headings,comma> [n_sources]
        Full-length impulse responses at RT60 target 0.4 s, one source per
        pyroomacoustics call (so per-cell times are known). Each worker process
        takes one heading. Head results are cached as float32 in
        .cache/kemar_followup/full_<model>_h<heading>.npy. Appends one record
        to b_timing.json.
    b_timing.py early
        The first 100 ms of every response, for all 40 x 40 cells and both
        receivers, by dropping the echoes that arrive after 100 ms before the
        expensive step. Caches early_head.npy / early_points.npy.
    b_timing.py verify
        Checks the early responses against every cached full-length one.

One thread per process (PRA_NUM_THREADS=1, set in common.py).
"""
import json
import os
import resource
import sys
import time
from multiprocessing import get_context

from common import *  # noqa: F401,F403

RESULT = OUT / "b_timing.json"


def _load_results():
    return json.load(open(RESULT)) if RESULT.exists() else {"runs": []}


def _full_heading(args):
    """One worker: one heading, sources one at a time. Returns timings."""
    model, heading, n_src = args
    hrtf = load_hrtf("slab") if model == "head" else None
    sources = list(range(N_DIR)) if n_src == N_DIR else [int(round(i * N_DIR / n_src)) for i in range(n_src)]
    per_cell, rirs, rt60 = [], [], []
    for s in sources:
        t0 = time.perf_counter()
        room = build_room(model, RT60_TARGET, heading, sources=[s], hrtf=hrtf)
        room.compute_rir()
        per_cell.append(time.perf_counter() - t0)
        rirs.append(rirs_as_array(room)[0])
        rt60.append(room.measure_rt60().ravel().tolist())
    n = max(r.shape[-1] for r in rirs)
    arr = np.zeros((len(rirs), 2, n), dtype=np.float32)
    for i, r in enumerate(rirs):
        arr[i, :, : r.shape[-1]] = r
    if n_src == N_DIR:
        np.save(CACHE / f"full_{model}_h{heading:02d}.npy", arr)
    return {
        "heading": heading, "sources": sources, "per_cell_s": per_cell,
        "rt60_s": rt60, "rir_len": n,
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,  # bytes on macOS
    }


def run_full(model, n_workers, headings, n_src):
    assert len(headings) == n_workers
    load0 = os.getloadavg()[0]
    t0 = time.perf_counter()
    jobs = [(model, h, n_src) for h in headings]
    if n_workers == 1:
        res = [_full_heading(jobs[0])]
    else:
        with get_context("spawn").Pool(n_workers) as pool:
            res = pool.map(_full_heading, jobs, chunksize=1)
    wall = time.perf_counter() - t0
    cells = sum(len(r["per_cell_s"]) for r in res)
    rec = {
        "kind": "full", "model": model, "n_workers": n_workers, "headings": headings,
        "n_sources_each": n_src, "cells": cells, "wall_s": wall,
        "cells_per_s": cells / wall,
        "mean_cell_s": float(np.mean([t for r in res for t in r["per_cell_s"]])),
        "median_cell_s": float(np.median([t for r in res for t in r["per_cell_s"]])),
        "peak_rss_gb_per_worker": [r["peak_rss_gb"] for r in res],
        "rt60_measured_s_mean": float(np.mean([x for r in res for row in r["rt60_s"] for x in row])),
        "rt60_measured_s_min_max": [float(np.min([x for r in res for row in r["rt60_s"] for x in row])),
                                    float(np.max([x for r in res for row in r["rt60_s"] for x in row]))],
        "rir_len_samples": max(r["rir_len"] for r in res),
        "load_avg_before": load0, "load_avg_after": os.getloadavg()[0],
        "workers": res,
    }
    out = _load_results()
    out["runs"].append(rec)
    json.dump(out, open(RESULT, "w"), indent=1)
    print({k: v for k, v in rec.items() if k != "workers"}, flush=True)


def _early_heading(args):
    """First WIN samples of every response for one heading (exact: see `verify`)."""
    model, heading = args
    t0 = time.perf_counter()
    if model == "points":
        room = build_room("points", RT60_TARGET, heading)
        room.compute_rir()  # cheap enough to do in full
    else:
        hrtf = load_hrtf("slab")
        room = build_room("head", RT60_TARGET, heading, hrtf=hrtf)
        room.image_source_model()
        for s, src in enumerate(room.sources):
            d = np.linalg.norm(src.images - HEAD[:, None], axis=0)
            late = np.floor(d / C * FS) >= WIN  # cannot touch the first WIN samples
            room.visibility[s][:, late] = False
        room.compute_rir()
    return heading, rirs_as_array(room, WIN), time.perf_counter() - t0


def run_early(n_workers=4):
    out = _load_results()
    for model in ("points", "head"):
        t0 = time.perf_counter()
        arr = np.zeros((N_DIR, N_DIR, 2, WIN), dtype=np.float32)
        per_heading = []
        with get_context("spawn").Pool(n_workers) as pool:
            for h, r, t in pool.imap_unordered(_early_heading, [(model, h) for h in range(N_DIR)]):
                arr[h] = r
                per_heading.append(t)
        wall = time.perf_counter() - t0
        np.save(CACHE / f"early_{model}.npy", arr)
        rec = {"kind": "early", "model": model, "n_workers": n_workers, "cells": N_DIR * N_DIR,
               "wall_s": wall, "cpu_s_sum_over_headings": float(np.sum(per_heading)),
               "per_cell_s": float(np.sum(per_heading) / (N_DIR * N_DIR))}
        out["runs"].append(rec)
        print(rec, flush=True)
    json.dump(out, open(RESULT, "w"), indent=1)


def run_verify():
    out = _load_results()
    worst = {}
    for model in ("head", "points"):
        early = np.load(CACHE / f"early_{model}.npy", mmap_mode="r")
        diffs, n_cells, peak = [], 0, 0.0
        for f in sorted(CACHE.glob(f"full_{model}_h*.npy")):
            h = int(f.stem[-2:])
            full = np.load(f)
            diffs.append(float(np.abs(full[..., :WIN] - early[h]).max()))
            peak = max(peak, float(np.abs(full).max()))
            n_cells += full.shape[0]
        if diffs:
            worst[model] = {"cells_checked": n_cells, "largest_abs_difference": max(diffs),
                            "largest_response_value": peak}
    out["early_vs_full"] = worst
    json.dump(out, open(RESULT, "w"), indent=1)
    print(worst)


def run_reading():
    """Cost of ONE reading with the recommended estimator (Hann, 5 ms from the detected
    onset at 10% of peak level, 200 Hz-8 kHz, lag +/-1 ms), head responses from the cache."""
    from scipy.signal import fftconvolve
    from scipy.signal.windows import hann
    early = np.load(CACHE / "early_head.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    n = int(0.005 * FS)
    w = hann(n, sym=False)
    f = np.fft.rfftfreq(2 * n, 1 / FS)
    band = (f >= 200) & (f <= 8000)

    def level(x):
        c = np.cumsum(np.concatenate(([0.0], x * x)))
        e = c[1:].copy()
        e[24:] -= c[1:-24]
        return e

    times = []
    for i in range(400):
        h, s = i % N_DIR, (7 * i) % N_DIR
        h_l, h_r = np.asarray(early[h, s, 0], float), np.asarray(early[h, s, 1], float)
        t0 = time.perf_counter()
        b = rng.standard_normal(BURST)
        x_l, x_r = fftconvolve(b, h_l)[:WIN], fftconvolve(b, h_r)[:WIN]
        e_l, e_r = level(x_l), level(x_r)
        st = max(0, int(np.argmax((e_l >= 0.01 * e_l.max()) | (e_r >= 0.01 * e_r.max()))) - 24)  # 0.1 of RMS = 0.01 of power
        X = np.fft.rfft(x_r[st: st + n] * w, 2 * n) * np.conj(np.fft.rfft(x_l[st: st + n] * w, 2 * n))
        X = np.where(band, X / (np.abs(X) + 1e-12), 0)
        cc = np.fft.irfft(X, 32 * n)
        m = int(16 * FS * 1e-3)
        _ = int(np.argmax(np.concatenate((cc[-m:], cc[: m + 1])))) - m
        times.append(time.perf_counter() - t0)
    ms = float(np.median(times) * 1e3)
    out = _load_results()
    out["one_reading_recommended_ms_median"] = ms
    out["k200_table_core_minutes_estimate"] = ms * 1e-3 * 1600 * 200 / 60
    out["one_reading_load_avg"] = os.getloadavg()[0]
    json.dump(out, open(RESULT, "w"), indent=1)
    print(f"one reading {ms:.2f} ms; K=200 table ~{out['k200_table_core_minutes_estimate']:.1f} core-min")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "reading":
        run_reading()
    if cmd == "full":
        model, n_workers = sys.argv[2], int(sys.argv[3])
        headings = [int(x) for x in sys.argv[4].split(",")]
        n_src = int(sys.argv[5]) if len(sys.argv) > 5 else N_DIR
        run_full(model, n_workers, headings, n_src)
    elif cmd == "early":
        run_early()
    elif cmd == "verify":
        run_verify()
