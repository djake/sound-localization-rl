"""Build HO4's head table with the pilot's pipeline. ~20-25 core-minutes, 5 workers.

    .venv/bin/python spikes/oq22_ho4/build_ho4.py [--workers 5]

Per heading task (40 tasks):
  * head responses with KEMAR (interp_order=None), image sources up to max_order 30, and the
    pilot's shortcut extended from 100 to 110 ms: images whose direct travel time is >= 110 ms
    are switched off (room.visibility) before compute_rir. 110 ms are stored (spec).
    The highest image order kept is recorded, to show max_order 30 is not binding.
  * K = 200 bursts per cell from the pilot's per-cell generator with a fresh table index (8),
    each convolved once with both ears (FFT, full length).
  * ITD, 5 ms ILD (Hann) and band ILD: the pilot's estimate() on the first 100 ms, unchanged
    (section 4.4 onset; 5 ms Hann GCC-PHAT 200 Hz-8 kHz, 16x, +/-1 ms, largest positive peak).
  * ILD at 20 / 50 / 100 ms: rectangular windows [onset, onset + W) from the same onset, as
    spikes/ild_window/build_windows.py. With 110 ms stored, the 100 ms window is exact.
Parts go to .cache/oq22_ho4/parts/ (a stopped build resumes); the table is assembled into
.cache/oq22_ho4/table_HO4.npz: itd_us, ild_db (5 ms), ild_band_db, ild_w20, ild_w50, ild_w100,
onset (40, 40, K) and rirs (40, 40, 2, 5280) float32, meta_json.
"""
import argparse
import json
import resource
import time
from multiprocessing import get_context

from common_o import *  # noqa: F401,F403

PARTS = CACHE / "parts"
PARTS.mkdir(exist_ok=True)
NFFT = 8192
NCONV = pc.BURST + WIN110 - 1          # 7679
W_N = {"w20": int(0.020 * FS), "w50": int(0.050 * FS), "w100": int(0.100 * FS)}


def clearance():
    """Smallest distance from any source position (and the head) to any wall, in m."""
    size = np.array(pc.BASE_SIZE)
    pts = np.array([pc.src_pos("HO4", s) for s in range(N_DIR)])
    d = np.minimum(pts, size - pts)
    return float(d.min()), {int(s): round(float(d[s].min()), 3) for s in np.argsort(d.min(1))[:4]}


def head_rirs_110(h, hrtf):
    room = pc.make_room("HO4", pc.EARLY_MAX_ORDER)
    for s in range(N_DIR):
        room.add_source(pc.src_pos("HO4", s))
    hp = pc.head_pos("HO4")
    rot = pc.Rotation3D([pc.AZ[h % N_DIR]], "z", degrees=True)
    room.add_microphone(hp, directivity=hrtf.get_mic_directivity("left", orientation=rot))
    room.add_microphone(hp, directivity=hrtf.get_mic_directivity("right", orientation=rot))
    room.image_source_model()
    n_img, max_order_kept = 0, 0
    for s, src in enumerate(room.sources):
        d = np.linalg.norm(src.images - hp[:, None], axis=0)
        late = np.floor(d / pc.C * FS) >= WIN110
        room.visibility[s][:, late] = False
        n_img += int((~late).sum())
        max_order_kept = max(max_order_kept, int(src.orders[~late].max()))
    room.compute_rir()
    out = np.zeros((N_DIR, 2, WIN110), dtype=np.float32)
    for m in range(2):
        for s in range(N_DIR):
            r = room.rir[m][s][:WIN110]
            out[s, m, : len(r)] = r
    return out, n_img, max_order_kept


def task(h):
    t0 = time.process_time()
    hrtf = pc.load_hrtf()
    rirs, n_img, mo = head_rirs_110(h, hrtf)
    t_rir = time.process_time() - t0
    keys = ("itd_us", "ild_db", "ild_band_db", "ild_w20", "ild_w50", "ild_w100")
    out = {k: np.zeros((N_DIR, K), np.float32) for k in keys}
    out["onset"] = np.zeros((N_DIR, K), np.int16)
    for s in range(N_DIR):
        hl = rirs[s, 0].astype(np.float64)
        hr = rirs[s, 1].astype(np.float64)
        B = pc.cell_rng(HO4_SEED_INDEX, h, s).standard_normal((K, pc.BURST))
        X = np.fft.rfft(B, NFFT, axis=1)
        xl = np.fft.irfft(X * np.fft.rfft(hl, NFFT), NFFT, axis=1)[:, :NCONV]
        xr = np.fft.irfft(X * np.fft.rfft(hr, NFFT), NFFT, axis=1)[:, :NCONV]
        cl = np.concatenate((np.zeros((K, 1)), np.cumsum(xl * xl, 1)), 1)
        cr = np.concatenate((np.zeros((K, 1)), np.cumsum(xr * xr, 1)), 1)
        for k in range(K):
            a, b = xl[k, :pc.WIN], xr[k, :pc.WIN]               # first 100 ms, as the pilot
            itd, ild5, ildb = pc.estimate(a, b)
            st = pc.detect_onset(a, b)
            out["itd_us"][s, k], out["ild_db"][s, k], out["ild_band_db"][s, k] = itd, ild5, ildb
            out["onset"][s, k] = st
            for wk, wn in W_N.items():
                e_ = st + wn
                assert e_ <= WIN110
                El, Er = cl[k, e_] - cl[k, st], cr[k, e_] - cr[k, st]
                out[f"ild_{wk}"][s, k] = 10 * np.log10((El + 1e-30) / (Er + 1e-30))
    np.savez(PARTS / f"HO4_h{h:02d}.npz", rirs=rirs, **out, cpu_rir_s=t_rir, cpu_total_s=time.process_time() - t0,
             n_images=n_img, max_order_kept=mo, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
    return h, t_rir, time.process_time() - t0, mo


def assemble():
    ps = [np.load(PARTS / f"HO4_h{h:02d}.npz") for h in range(N_DIR)]
    keys = ("itd_us", "ild_db", "ild_band_db", "ild_w20", "ild_w50", "ild_w100", "onset", "rirs")
    d = {k: np.stack([p[k] for p in ps]) for k in keys}
    cmin, cdet = clearance()
    meta = dict(table="HO4", room=pc.ROOMS["HO4"], fs_hz=FS, k=K, build_seed=pc.BUILD_SEED,
                seed_table_index=HO4_SEED_INDEX, burst_ms=50, stored_response_ms=110,
                shortcut="images with direct travel time >= 110 ms switched off before compute_rir",
                early_max_order=pc.EARLY_MAX_ORDER,
                max_image_order_kept=int(max(int(p["max_order_kept"]) for p in ps)),
                estimator="pilot estimate() on the first 100 ms: onset 10% combined level - 0.5 ms; 5 ms Hann; "
                          "GCC-PHAT 200 Hz-8 kHz, 16x, lag +/-1 ms, largest positive peak; ild_db = 5 ms Hann "
                          "energy ratio; ild_w20/50/100 = rectangular [onset, onset + W), all frequencies",
                head="MIT KEMAR normal pinna, interp_order=None",
                min_wall_clearance_m=cmin, nearest_sources_clearance_m=cdet,
                cpu_rir_s=float(sum(float(p["cpu_rir_s"]) for p in ps)),
                cpu_total_s=float(sum(float(p["cpu_total_s"]) for p in ps)),
                images_kept_per_heading=float(np.mean([int(p["n_images"]) for p in ps])),
                peak_rss_gb_max=float(max(float(p["peak_rss_gb"]) for p in ps)))
    np.savez(ho4_path(), **d, meta_json=json.dumps(meta))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    cmin, _ = clearance()
    assert cmin >= 0.3, cmin
    print(f"min clearance {cmin:.3f} m", flush=True)
    jobs = [h for h in range(N_DIR) if not (PARTS / f"HO4_h{h:02d}.npz").exists()]
    t0 = time.perf_counter()
    if jobs:
        with get_context("spawn").Pool(a.workers) as pool:
            for i, (h, tr, tt, mo) in enumerate(pool.imap_unordered(task, jobs), 1):
                print(f"{i}/{len(jobs)} h{h:02d} cpu rir {tr:.0f}s total {tt:.0f}s max order {mo} "
                      f"elapsed {time.perf_counter()-t0:.0f}s", flush=True)
    meta = assemble()
    meta["wall_min_last_run"] = (time.perf_counter() - t0) / 60
    json.dump({k: v for k, v in meta.items() if k != "room"} | {"materials": meta["room"]["materials"]},
              open(RESULTS / "build_ho4.json", "w"), indent=1)
    print({k: meta[k] for k in ("cpu_rir_s", "cpu_total_s", "max_image_order_kept", "min_wall_clearance_m")})
