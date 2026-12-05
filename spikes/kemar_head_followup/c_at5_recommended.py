"""AT5 with the recommended estimator: echo-free head table vs. the raw KEMAR responses.

Raw = the measured left/right impulse responses at the nearest measured direction (48 kHz copy),
convolved with the same 20 bursts per direction and read with the same estimator setting
(c_analyze.RECOMMENDED). Writes c_at5_recommended.json. ~10 s.
"""
import json

from scipy.signal import fftconvolve

from common import *  # noqa: F401,F403
from c_onset import SET_INDEX, SEED, _one_burst, readings_path
from c_analyze import RECOMMENDED

hrtf = load_hrtf("slab")
az = np.rad2deg(hrtf.source_locs[0]); col = np.rad2deg(hrtf.source_locs[1])
cart = np.stack([np.sin(np.deg2rad(col)) * np.cos(np.deg2rad(az)),
                 np.sin(np.deg2rad(col)) * np.sin(np.deg2rad(az)), np.cos(np.deg2rad(col))], axis=1)
d = np.load(readings_path("head", "echo-free"))
si = SET_INDEX[RECOMMENDED]
step = float(d["step_us"])
table = np.median(d["itd_steps"][0, :, :, si, 0] * step, axis=1)  # (40,)
raw = np.zeros(N_DIR)
for k in range(N_DIR):
    a = np.deg2rad(AZ[k])
    i = int(np.argmax(cart @ np.array([np.cos(a), np.sin(a), 0.0])))
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=SEED, spawn_key=(9, k))))
    vals = []
    for _ in range(20):
        b = rng.standard_normal(BURST)
        x_l = np.pad(fftconvolve(b, hrtf.impulse_responses[i, 0]), (0, WIN))[:WIN]
        x_r = np.pad(fftconvolve(b, hrtf.impulse_responses[i, 1]), (0, WIN))[:WIN]
        r, _ = _one_burst(x_l, x_r, 0)
        vals.append(r[si, 0] * step)
    raw[k] = np.median(vals)
diff = np.abs(table - raw)
out = {"setting": "|".join(map(str, RECOMMENDED)), "largest_us": float(diff.max()),
       "median_us": float(np.median(diff)), "pass_1_sample": bool(diff.max() <= SAMPLE_US),
       "table_us": table.round(1).tolist(), "raw_us": raw.round(1).tolist(),
       "broadband_table_us": np.load(OUT / "a_echo_free_head_table_us.npy")[0].round(1).tolist()}
json.dump(out, open(OUT / "c_at5_recommended.json", "w"), indent=1)
print({k: v for k, v in out.items() if not isinstance(v, list)})
print("recommended-estimator echo-free curve:", table[:21].round(0))
print("broadband curve:                      ", np.array(out["broadband_table_us"][:21]).round(0))
