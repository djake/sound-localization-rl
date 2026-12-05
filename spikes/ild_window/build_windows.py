"""Stage 1: longer-window ILDs from the stored head responses (no table rebuild).

    .venv/bin/python spikes/ild_window/build_windows.py [table ...] [--workers 5]

For every table and cell: regenerate the pilot's 200 bursts (same per-cell generator, so
burst k is the burst behind the stored itd_us[..., k]), convolve each burst with the left
and right stored responses ONCE (full convolution, 7199 samples), detect the onset with the
pilot's detector on the first 100 ms, then measure
    ild_w5r  : 5 ms Hann (the pilot's estimator, recomputed only as a pipeline check)
    ild_w20, ild_w50, ild_w100 : rectangular windows [onset, onset + W)
Also, per cell, the truncation analysis for the stored 100 ms responses: the EXPECTED window
energy for white noise (sum over window samples t of sum_{tau = t-2399..t} h(tau)^2), with the
response as stored and with its tail extended past 100 ms in two ways:
    flat  : the mean h^2 of the last 10 ms, held constant (an upper bound on the missing tail)
    rt60  : the same level, decaying at the room's broadband T30 (slowest decay measured)
Writes .cache/ild_window/ild_<table>.npz and results/build_windows_timing.json.
"""
import argparse
import json
import time
from multiprocessing import get_context

from common_w import *  # noqa: F401,F403

NFFT = 8192
NCONV = BURST + WIN - 1        # 7199
W_N = {f"w{w}": int(w * FS / 1000) for w in WINDOWS_MS}
EXT_N = 1200                   # samples appended for the tail extension (25 ms, ample)
TAIL_REF = int(0.010 * FS)     # last 10 ms of the stored response sets the tail level
BLOCK = 8                      # headings per task


def onsets(xl, xr):
    """Pilot detector, vectorised over rows: x arrays (n, >= WIN); uses the first WIN samples."""
    def level(x):
        c = np.concatenate((np.zeros((x.shape[0], 1)), np.cumsum(x * x, axis=1)), axis=1)
        e = c[:, 1:].copy()
        e[:, ENV_N:] -= c[:, 1:-ENV_N]
        return np.sqrt(np.maximum(e, 0) / ENV_N)
    el, er = level(xl[:, :WIN]), level(xr[:, :WIN])
    comb = np.sqrt(el ** 2 + er ** 2)
    first = np.argmax(comb >= 0.1 * comb.max(axis=1, keepdims=True), axis=1)
    return np.maximum(0, first - ENV_N)


def expected_energy(h2, st, wn):
    """Expected energy in [st, st + wn) of (unit white noise burst of BURST samples) * h."""
    c = np.concatenate(([0.0], np.cumsum(h2)))
    L = len(h2)
    t = np.arange(st, st + wn)
    hi = np.minimum(t, L - 1) + 1
    lo = np.clip(t - BURST + 1, 0, L)
    return float(np.sum(c[hi] - c[lo]))


def task(args):
    name, h0 = args
    t0 = time.process_time()
    ti = ALL_TABLES.index(name)
    rirs = np.load(pilot_table_path(name))["rirs"][h0: h0 + BLOCK].astype(np.float64)
    rt_bb = rt60_broadband()[name]
    nh = rirs.shape[0]
    out = {k: np.zeros((nh, N_DIR, K), np.float32) for k in ("ild_w5r", "ild_w20", "ild_w50", "ild_w100")}
    out["onset"] = np.zeros((nh, N_DIR, K), np.int16)
    trunc = {f"{v}_{w}": np.zeros((nh, N_DIR), np.float64) for v in ("trunc", "flat", "rt60") for w in W_N}
    miss = {f"missfrac_{v}_{e}": np.zeros((nh, N_DIR)) for v in ("flat", "rt60") for e in ("l", "r")}
    tail_db = np.zeros((nh, N_DIR))
    idx5 = np.arange(WIN5_N)
    for j in range(nh):
        h = h0 + j
        for s in range(N_DIR):
            hl, hr = rirs[j, s, 0], rirs[j, s, 1]
            B = cell_rng(ti, h, s).standard_normal((K, BURST))
            X = np.fft.rfft(B, NFFT, axis=1)
            xl = np.fft.irfft(X * np.fft.rfft(hl, NFFT), NFFT, axis=1)[:, :NCONV]
            xr = np.fft.irfft(X * np.fft.rfft(hr, NFFT), NFFT, axis=1)[:, :NCONV]
            st = onsets(xl, xr)
            out["onset"][j, s] = st
            rows = np.arange(K)[:, None]
            ii = st[:, None] + idx5
            a, b = xl[rows, ii] * HANN5, xr[rows, ii] * HANN5
            out["ild_w5r"][j, s] = 10 * np.log10((np.sum(a * a, 1) + 1e-30) / (np.sum(b * b, 1) + 1e-30))
            cl = np.concatenate((np.zeros((K, 1)), np.cumsum(xl * xl, 1)), 1)
            cr = np.concatenate((np.zeros((K, 1)), np.cumsum(xr * xr, 1)), 1)
            r = np.arange(K)
            for wk, wn in W_N.items():
                e_ = np.minimum(st + wn, NCONV)
                El = cl[r, e_] - cl[r, st]
                Er = cr[r, e_] - cr[r, st]
                out[f"ild_{wk}"][j, s] = 10 * np.log10((El + 1e-30) / (Er + 1e-30))
            # ---- truncation analysis (deterministic, at the cell's median onset)
            stm = int(np.median(st))
            exts = {}
            for ear, hh in (("l", hl), ("r", hr)):
                h2 = hh * hh
                lvl = h2[-TAIL_REF:].mean()
                n = np.arange(EXT_N)
                flat = np.full(EXT_N, lvl)
                # level referenced to the centre of the last 10 ms, decaying 60 dB per RT60
                dec = lvl * 10 ** (-6.0 * (n + TAIL_REF / 2) / (rt_bb * FS)) if rt_bb > 0 else np.zeros(EXT_N)
                exts[ear] = dict(trunc=h2, flat=np.concatenate((h2, flat)), rt60=np.concatenate((h2, dec)))
            for wk, wn in W_N.items():
                for v in ("trunc", "flat", "rt60"):
                    El = expected_energy(exts["l"][v], stm, wn)
                    Er = expected_energy(exts["r"][v], stm, wn)
                    trunc[f"{v}_{wk}"][j, s] = 10 * np.log10((El + 1e-300) / (Er + 1e-300))
            for v in ("flat", "rt60"):
                for ear in ("l", "r"):
                    full = expected_energy(exts[ear][v], stm, W_N["w100"])
                    tr = expected_energy(exts[ear]["trunc"], stm, W_N["w100"])
                    miss[f"missfrac_{v}_{ear}"][j, s] = (full - tr) / max(full, 1e-300)
            e2 = hl * hl + hr * hr
            tail_db[j, s] = 10 * np.log10(max(e2[-TAIL_REF:].sum(), 1e-300) / e2.sum())
    part = CACHE / "parts"
    part.mkdir(exist_ok=True)
    np.savez(part / f"{name}_h{h0:02d}.npz", **out, **{f"exp_{k}": v for k, v in trunc.items()}, **miss,
             tail10ms_share_db=tail_db, cpu_s=time.process_time() - t0)
    return name, h0, time.process_time() - t0


def assemble(name):
    part = CACHE / "parts"
    ps = [np.load(part / f"{name}_h{h0:02d}.npz") for h0 in range(0, N_DIR, BLOCK)]
    keys = [k for k in ps[0].files if k != "cpu_s"]
    d = {k: np.concatenate([p[k] for p in ps]) for k in keys}
    cpu = float(sum(float(p["cpu_s"]) for p in ps))
    meta = dict(table=name, windows_ms=WINDOWS_MS, window_shape="rectangular [onset, onset+W)",
                onset="pilot detector (10% combined level - 0.5 ms) on the first 100 ms of each burst",
                bursts="pilot per-cell generator, seed 138, spawn key (table index, heading, source)",
                ild_w5r="5 ms Hann recomputed (pipeline check against the stored ild_db)",
                cpu_s=cpu)
    np.savez(window_path(name), **d, meta_json=json.dumps(meta))
    return cpu


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tables", nargs="*", default=ALL_TABLES)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    jobs = [(n, h0) for n in a.tables for h0 in range(0, N_DIR, BLOCK)
            if not (CACHE / "parts" / f"{n}_h{h0:02d}.npz").exists()]
    print(f"{len(jobs)} tasks", flush=True)
    t0 = time.perf_counter()
    if jobs:
        with get_context("spawn").Pool(a.workers) as pool:
            for i, (n, h0, c) in enumerate(pool.imap_unordered(task, jobs), 1):
                print(f"{i}/{len(jobs)} {n} h{h0:02d} cpu {c:.0f}s elapsed {time.perf_counter()-t0:.0f}s", flush=True)
    tp = RESULTS / "build_windows_timing.json"
    timing = json.load(open(tp)) if tp.exists() else {}
    for n in a.tables:
        timing[n] = dict(cpu_min=assemble(n) / 60)
        print("assembled", n, timing[n], flush=True)
    timing["_wall_min_last_run"] = (time.perf_counter() - t0) / 60
    timing["_workers"] = a.workers
    json.dump(timing, open(tp, "w"), indent=1)
