"""Control: is the room really invisible, or only to the 5 ms early window?
Broadband ILD and plain GCC-PHAT ITD over the FULL first 100 ms (no taper, all frequencies),
heading 0, all 40 sources, 10 bursts per cell, from the cached early responses.
Writes results/control_full_window.json. ~1 min."""
import json
from common import *  # noqa

out = {}
for name in ALL_TABLES:
    rirs = np.load(table_path(name))["rirs"][0]        # heading 0: (40, 2, WIN)
    ild = np.zeros((N_DIR, 10)); dr = np.zeros(N_DIR)
    for s in range(N_DIR):
        rng = cell_rng(77, 0, s)
        for k in range(10):
            b = rng.standard_normal(BURST)
            xl = fftconvolve(b, rirs[s, 0].astype(float))[:WIN]
            xr = fftconvolve(b, rirs[s, 1].astype(float))[:WIN]
            ild[s, k] = 10 * np.log10(np.sum(xl ** 2) / np.sum(xr ** 2))
        # share of response energy (both ears) after the first 5 ms following the direct sound
        e = (rirs[s].astype(float) ** 2).sum(0)
        on = int(np.argmax(np.cumsum(e) > 0.01 * e.sum()))
        dr[s] = 10 * np.log10(e[on:on + 240].sum() / max(e[on + 240:].sum(), 1e-30))
    m = ild.mean(1)
    out[name] = dict(full_window_ild_by_rel_db=m.round(2).tolist(),
                     full_window_ild_at_90_db=float(m[10]), full_window_ild_at_45_db=float(m[5]),
                     early5ms_to_rest_of_100ms_energy_db_median=float(np.median(dr)))
    print(name, f"full-window ILD at 45/90/108 deg: {m[5]:.1f} / {m[10]:.1f} / {m[12]:.1f} dB;"
          f" first-5ms vs rest-of-100ms energy {np.median(dr):.1f} dB", flush=True)
json.dump(out, open(RESULTS / "control_full_window.json", "w"), indent=1)
