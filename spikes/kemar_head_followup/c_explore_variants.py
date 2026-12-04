"""Part C, exploration: why do short windows give outliers with the head, and what fixes it?

Head, heading 0, all 40 source directions, window placed from the known
emission time. Compares plain GCC-PHAT with two standard changes:
  - a tapered (Hann) window instead of a hard cut, and
  - using only part of the frequency range inside GCC-PHAT (the PHAT-weighted
    spectrum is set to zero outside the band).
Each variant is scored twice: against the broadband echo-free table from
a_rotation.py ("table"), and against the echo-free reading of the SAME band on
the full window ("own"), since a head's ITD is not the same at every frequency.

Usage: c_explore_variants.py [n_bursts=10]     Writes c_explore_variants.json. ~2 min.
"""
import json
import sys

from scipy.signal import fftconvolve
from scipy.signal.windows import hann

from common import *  # noqa: F401,F403

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
BANDS = {"all": None, "200-20k": (200, 20000), "200-12k": (200, 12000), "200-8k": (200, 8000),
         "200-4k": (200, 4000), "200-3k": (200, 3000), "200-1.5k": (200, 1500)}
LENGTHS_MS = [3, 5, 10, 20]
INTERP = 16


def itd_all_bands(a, b, lag_us=LAG_HEAD_US):
    n = len(a) + len(b)
    X = np.fft.rfft(b, n=n) * np.conj(np.fft.rfft(a, n=n))
    X /= np.abs(X) + 1e-12
    f = np.fft.rfftfreq(n, 1 / FS)
    m = int(INTERP * FS * lag_us * 1e-6)
    out = []
    for band in BANDS.values():
        Y = X if band is None else np.where((f >= band[0]) & (f <= band[1]), X, 0)
        cc = np.fft.irfft(Y, n=INTERP * n)
        cc = np.concatenate((cc[-m:], cc[: m + 1]))
        out.append((int(np.argmax(cc)) - m) / (INTERP * FS) * 1e6)
    return out


if __name__ == "__main__":
    hrtf = load_hrtf("slab")
    room = build_room("head", 0, 0, hrtf=hrtf)
    room.compute_rir()
    rirs = {"echo-free": rirs_as_array(room, WIN).astype(float),
            "RT60 0.4": np.load(CACHE / "early_head.npy", mmap_mode="r")[0].astype(float)}
    table = np.load(OUT / "a_echo_free_head_table_us.npy")[0]
    start = json.load(open(OUT / "c_arrival.json"))["known_start_sample"]["head"]
    rng = np.random.default_rng(7)
    bursts = rng.standard_normal((N_DIR, N, BURST))

    # own reference: echo-free, full window, same band (the same for every burst)
    own = np.array([itd_all_bands(*[fftconvolve(bursts[s, 0], rirs["echo-free"][s, m])[:WIN] for m in range(2)])
                    for s in range(N_DIR)])  # (40, n_bands)
    out = {"n_bursts": N, "own_reference_us": {b: own[:, i].round(1).tolist() for i, b in enumerate(BANDS)},
           "own_vs_table_largest_us": {b: float(np.abs(own[:, i] - table).max()) for i, b in enumerate(BANDS)},
           "rows": []}
    for room_name, R in rirs.items():
        for L in LENGTHS_MS:
            n = int(L * FS / 1000)
            for taper_name, w in (("hard cut", np.ones(n)), ("Hann", hann(n, sym=False))):
                r = np.zeros((N_DIR, N, len(BANDS)))
                for s in range(N_DIR):
                    for k in range(N):
                        x = [fftconvolve(bursts[s, k], R[s, m])[:WIN][start: start + n] * w for m in range(2)]
                        r[s, k] = itd_all_bands(x[0], x[1])
                for i, b in enumerate(BANDS):
                    e_t = np.abs(r[:, :, i] - table[:, None])
                    e_o = np.abs(r[:, :, i] - own[:, None, i])
                    med = np.median(r[:, :, i], axis=1)
                    row = {"room": room_name, "window_ms": L, "taper": taper_name, "band": b,
                           "vs_table_median_us": float(np.median(e_t)),
                           "vs_table_frac_gt_1_sample": float((e_t > SAMPLE_US).mean()),
                           "vs_table_frac_gt_100us": float((e_t > 100).mean()),
                           "vs_own_median_us": float(np.median(e_o)),
                           "vs_own_frac_gt_1_sample": float((e_o > SAMPLE_US).mean()),
                           "vs_own_frac_gt_100us": float((e_o > 100).mean()),
                           "cells_median_within_1_sample_of_table": float((np.abs(med - table) <= SAMPLE_US).mean()),
                           "cells_median_within_1_sample_of_own": float((np.abs(med - own[:, i]) <= SAMPLE_US).mean()),
                           "scatter_us_median_cell_std": float(np.median(r[:, :, i].std(1)))}
                    out["rows"].append(row)
                    print(f"{room_name:9s} {L:2d} ms {taper_name:8s} {b:8s} | table: med {row['vs_table_median_us']:5.1f} "
                          f">1s {row['vs_table_frac_gt_1_sample']:.3f} >100 {row['vs_table_frac_gt_100us']:.3f} cells {row['cells_median_within_1_sample_of_table']:.3f}"
                          f" | own: med {row['vs_own_median_us']:5.1f} >1s {row['vs_own_frac_gt_1_sample']:.3f} "
                          f">100 {row['vs_own_frac_gt_100us']:.3f} cells {row['cells_median_within_1_sample_of_own']:.3f}"
                          f" | scatter {row['scatter_us_median_cell_std']:.1f}", flush=True)
    print("own vs table, largest difference (us):", out["own_vs_table_largest_us"])
    json.dump(out, open(OUT / "c_explore_variants.json", "w"), indent=1)
