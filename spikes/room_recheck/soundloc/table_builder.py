"""Lookup-table builder, point mics (spec/components/acoustic_table.md section 2).

    python -m soundloc.table_builder <table_config.toml> [--out DIR] [--jobs N]

In this spike, run it through spikes/room_recheck/build_table.py (same arguments),
which puts this folder on the import path.
"""
import argparse
import datetime
import json
import math
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import fftconvolve

from . import config as config_mod
from . import grid
from .itd import estimate_itd_us

SCHEMA_VERSION = 1


def resolve_max_lag_us(cfg):
    v = cfg["estimator"]["max_lag_us"]
    if v == "b_over_c":
        return cfg["receiver"]["mic_spacing_m"] / cfg["build"]["speed_of_sound_m_s"] * 1e6
    return float(v)


def cell_rng(build_seed, heading_idx, source_idx):
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(entropy=build_seed, spawn_key=(heading_idx, source_idx)))
    )


def _build_heading(args):
    """All cells of one heading. Runs in a worker process. Returns (h, itd[n, K], rt60 array or None, timing)."""
    cfg, h = args
    import pyroomacoustics as pra

    t_wall, t_cpu = time.perf_counter(), time.process_time()
    n = cfg["grid"]["n_directions"]
    K = cfg["build"]["readings_per_cell"]
    fs = cfg["build"]["fs_hz"]
    c = cfg["build"]["speed_of_sound_m_s"]
    size = list(cfg["room"]["size_m"])
    head = np.array(cfg["room"]["head_position_m"], dtype=float)
    rt60_target = cfg["room"]["rt60_target_s"]
    b = cfg["receiver"]["mic_spacing_m"]
    dist = cfg["source"]["distance_m"]
    snr_db = cfg["source"]["mic_snr_db"]
    burst_len = int(round(fs * cfg["source"]["burst_ms"] / 1000))
    win_len = int(round(fs * cfg["estimator"]["window_ms"] / 1000))
    max_lag_us = resolve_max_lag_us(cfg)
    upsample = cfg["estimator"]["upsample"]

    pra.constants.set("c", c)
    # Step 1: room.
    if rt60_target == 0:
        room = pra.ShoeBox(size, fs=fs, max_order=0)
    else:
        e_abs, max_order = pra.inverse_sabine(rt60_target, size, c=c)
        room = pra.ShoeBox(size, fs=fs, materials=pra.Material(e_abs), max_order=max_order)
    # Step 2: one source per grid direction, at the head's height.
    for s in range(n):
        th = grid.idx_to_rad(s, n=n)
        room.add_source(head + dist * np.array([math.cos(th), math.sin(th), 0.0]))
    # Step 3: mics for this heading. Left = head + (b/2)(-sin h, cos h, 0); right = opposite offset.
    hh = grid.idx_to_rad(h, n=n)
    off = (b / 2) * np.array([-math.sin(hh), math.cos(hh), 0.0])
    room.add_microphone_array(np.stack([head + off, head - off], axis=1))  # column 0 = left, 1 = right
    # Step 4: impulse responses.
    room.compute_rir()
    rt60 = None if rt60_target == 0 else np.asarray(room.measure_rt60(), dtype=float)
    t_rir = time.perf_counter() - t_wall

    # pyroomacoustics puts half its fractional-delay filter (40 samples) in front of every
    # response. Skip it so that the window starts when the burst is emitted (step 5.3).
    lead = pra.constants.get("frac_delay_length") // 2
    out = np.empty((n, K), dtype=np.float32)
    for s in range(n):
        h_l = np.asarray(room.rir[0][s])[: lead + win_len]
        h_r = np.asarray(room.rir[1][s])[: lead + win_len]
        rng = cell_rng(cfg["build"]["seed"], h, s)
        for k in range(K):
            burst = rng.standard_normal(burst_len)  # 5.1: fresh white-noise burst
            x = np.zeros((2, win_len))
            for m, hm in enumerate((h_l, h_r)):  # 5.2 convolve, 5.3 keep the window
                y = fftconvolve(burst, hm)[lead : lead + win_len]
                x[m, : len(y)] = y
            if snr_db != "none":  # 5.4: independent white noise on each mic
                p_sig = float(np.mean(x**2))
                x = x + math.sqrt(p_sig / 10 ** (snr_db / 10)) * rng.standard_normal(x.shape)
            out[s, k] = estimate_itd_us(x[0], x[1], fs, max_lag_us, upsample)  # 5.5
    timing = {"wall_s": time.perf_counter() - t_wall, "cpu_s": time.process_time() - t_cpu, "rir_wall_s": t_rir}
    return h, out, rt60, timing


def build_table(cfg, jobs=1, progress=None, return_timing=False):
    """Returns (itd_us float32 [n, n, K], meta dict). `cfg` is a validated table config."""
    import pyroomacoustics as pra

    cfg_plain = config_mod.thaw(config_mod.validate_table_config(cfg))
    n = cfg_plain["grid"]["n_directions"]
    K = cfg_plain["build"]["readings_per_cell"]
    itd = np.empty((n, n, K), dtype=np.float32)
    rt60s = [None] * n
    timings = [None] * n
    tasks = [(cfg_plain, h) for h in range(n)]
    t0 = time.perf_counter()

    def take(res):
        h, out, rt60, timing = res
        itd[h] = out
        rt60s[h] = rt60
        timings[h] = timing
        if progress:
            progress(h, n, time.perf_counter() - t0)

    if jobs <= 1:
        for task in tasks:
            take(_build_heading(task))
    else:
        with mp.get_context("spawn").Pool(jobs) as pool:
            for res in pool.imap_unordered(_build_heading, tasks):
                take(res)
    wall = time.perf_counter() - t0

    rt60_measured = None
    if cfg_plain["room"]["rt60_target_s"] != 0:
        rt60_measured = float(np.mean(np.stack(rt60s)))  # mean over headings, mics and sources, fixed order
    meta = {
        "schema_version": SCHEMA_VERSION,
        "table_id": cfg_plain["table_id"],
        "config": cfg_plain,
        "rt60_measured_s": rt60_measured,
        "max_lag_us": resolve_max_lag_us(cfg_plain),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pyroomacoustics": pra.__version__,
        },
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    if return_timing:
        timing = {
            "jobs": jobs,
            "wall_s": wall,
            "sum_worker_wall_s": sum(t["wall_s"] for t in timings),
            "sum_worker_cpu_s": sum(t["cpu_s"] for t in timings),
            "sum_rir_wall_s": sum(t["rir_wall_s"] for t in timings),
        }
        return itd, meta, timing
    return itd, meta


def save_table(itd_us, meta, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{meta['table_id']}.npz"
    np.savez(path, itd_us=itd_us.astype(np.float32), meta_json=np.array(json.dumps(meta)))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--out", default=".cache/tables/")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args(argv)
    cfg = config_mod.load_table_config(args.config)
    print(f"building {cfg['table_id']} with {args.jobs} job(s)", flush=True)

    done = [0]

    def progress(h, n, elapsed):
        done[0] += 1
        print(f"  heading {h:2d} done ({done[0]}/{n}), {elapsed:6.1f} s elapsed", flush=True)

    itd, meta, timing = build_table(cfg, jobs=args.jobs, progress=progress, return_timing=True)
    path = save_table(itd, meta, args.out)
    (Path(args.out) / f"{meta['table_id']}.timing.json").write_text(json.dumps(timing, indent=2))
    print(f"measured RT60: {meta['rt60_measured_s']}")
    print(f"timing: {json.dumps(timing)}")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
