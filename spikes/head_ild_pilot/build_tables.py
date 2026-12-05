"""Build the head tables: 40 headings x 40 sources x K = 200 readings of (ITD, ILD, band ILD).

    .venv/bin/python spikes/head_ild_pilot/build_tables.py [table ...] [--workers 5]

Tables: echo_free and the 7 rooms in common.ROOMS (default: all). One worker task per
(table, heading): the first 100 ms of the 40 head responses (the shortcut), then K
readings per cell with the early-sound estimator. Each task saves its part to
.cache/head_ild_pilot/parts/ as soon as it finishes, so a stopped build resumes.
When all 40 headings of a table exist they are assembled into
.cache/head_ild_pilot/table_<name>.npz:
    itd_us, ild_db, ild_band_db : float32 (40, 40, K), indexed [heading][source][k]
    rirs                        : float32 (40, 40, 2, 4800), the early responses
    meta_json                   : build settings and timings
Every cell has its own generator (seed 138, spawn key (table index, heading, source)),
so worker count and order do not change the result.
"""
import argparse
import json
import resource
import time
from multiprocessing import get_context

from common import *  # noqa: F401,F403

PARTS = CACHE / "parts"
PARTS.mkdir(exist_ok=True)


def part_path(name, h):
    return PARTS / f"{name}_h{h:02d}.npz"


def task(args):
    name, h = args
    t0 = time.process_time()
    w0 = time.perf_counter()
    hrtf = load_hrtf()
    rirs, n_img = early_head_rirs(name, h, hrtf)
    t_rir = time.process_time() - t0
    ti = ALL_TABLES.index(name)
    rd = np.zeros((N_DIR, K, 3), dtype=np.float32)
    for s in range(N_DIR):
        rd[s] = cell_readings(rirs[s], cell_rng(ti, h, s))
    t_all = time.process_time() - t0
    np.savez(part_path(name, h), readings=rd, rirs=rirs, cpu_rir_s=t_rir, cpu_total_s=t_all,
             wall_s=time.perf_counter() - w0, n_images=n_img,
             peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
    return name, h, t_rir, t_all


def assemble(name, wall_s=None):
    parts = [np.load(part_path(name, h)) for h in range(N_DIR)]
    rd = np.stack([p["readings"] for p in parts])          # (40, 40, K, 3)
    rirs = np.stack([p["rirs"] for p in parts])
    meta = dict(table=name, room=ROOMS.get(name, "echo-free (max_order 0, base geometry)"),
                fs_hz=FS, k=K, build_seed=BUILD_SEED, burst_ms=50, early_window_ms=100,
                estimator="onset 10% combined level - 0.5 ms; 5 ms Hann; GCC-PHAT 200 Hz-8 kHz, "
                          "16x upsample, lag +/-1 ms, largest positive peak; ILD = 10log10(E_l/E_r) "
                          "of the same windowed 5 ms (all frequencies); ild_band = same in 200 Hz-8 kHz",
                head="MIT KEMAR normal pinna, interp_order=None",
                early_max_order=EARLY_MAX_ORDER,
                cpu_rir_s=float(sum(float(p["cpu_rir_s"]) for p in parts)),
                cpu_total_s=float(sum(float(p["cpu_total_s"]) for p in parts)),
                images_kept_per_heading=float(np.mean([int(p["n_images"]) for p in parts])),
                peak_rss_gb_max=float(max(float(p["peak_rss_gb"]) for p in parts)),
                wall_s_this_run=wall_s)
    np.savez(table_path(name), itd_us=rd[..., 0], ild_db=rd[..., 1], ild_band_db=rd[..., 2],
             rirs=rirs, meta_json=json.dumps(meta))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tables", nargs="*", default=ALL_TABLES)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    jobs = [(n, h) for n in a.tables for h in range(N_DIR) if not part_path(n, h).exists()]
    print(f"{len(jobs)} heading tasks to run", flush=True)
    t0 = time.perf_counter()
    first_seen, last_seen = {}, {}
    if jobs:
        with get_context("spawn").Pool(a.workers) as pool:
            for i, (n, h, tr, tt) in enumerate(pool.imap_unordered(task, jobs), 1):
                el = time.perf_counter() - t0
                first_seen.setdefault(n, el - tt)
                last_seen[n] = el
                print(f"{i}/{len(jobs)} {n} h{h:02d} cpu rir {tr:.1f}s total {tt:.1f}s  elapsed {el:.0f}s",
                      flush=True)
    timing = {}
    tpath = RESULTS / "build_timing.json"
    if tpath.exists():
        timing = json.load(open(tpath))
    for n in a.tables:
        if all(part_path(n, h).exists() for h in range(N_DIR)):
            meta = assemble(n)
            rec = dict(cpu_rir_min=meta["cpu_rir_s"] / 60, cpu_total_min=meta["cpu_total_s"] / 60,
                       images_kept_per_heading=meta["images_kept_per_heading"],
                       peak_rss_gb=meta["peak_rss_gb_max"])
            if n in last_seen:
                rec["approx_wall_min_shared_pool"] = (last_seen[n] - max(0.0, first_seen[n])) / 60
            timing[n] = {**timing.get(n, {}), **rec}
            print("assembled", n, rec, flush=True)
    timing["_total_wall_min_last_run"] = (time.perf_counter() - t0) / 60
    timing["_workers"] = a.workers
    json.dump(timing, open(tpath, "w"), indent=1)
