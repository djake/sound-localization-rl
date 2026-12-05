"""Part C, step 3: score every estimator setting from c_onset.py.

Reference for a reverberant cell = the median echo-free reading of the SAME setting at the
same relative direction (what AT6 compares against). Part A showed echo-free readings depend
only on the relative direction, so the echo-free run at heading 0 serves every heading.
A second reference, the broadband echo-free table from a_rotation.py, is also reported.

Per setting and lag limit:
  med_abs_us       median |reading - reference| over all readings
  gt1s, gt100      fraction of readings off by > 1 sample (20.8 us), > 100 us
  wrong_side       fraction of readings with the opposite sign to the reference (cells whose
                   reference is more than 1 sample from zero)
  scatter_us       median over cells of the burst-to-burst standard deviation
  at6_cells        fraction of cells whose median reading is within 1 sample of the reference
  at6_wrong_cells  number of cells whose median is on the wrong side by more than 1 sample
  ef_gt1s, ef_gt100  the same outlier rates in the ECHO-FREE room (the estimator's own misses)

Usage: c_analyze.py [tag]      Writes c_summary.json and c_recommended_cells.npz.
"""
import json
import sys

from common import *  # noqa: F401,F403
from c_onset import LAGS_US, SETTINGS, THRESHOLDS, readings_path

TAG = sys.argv[1] if len(sys.argv) > 1 else None
RECOMMENDED = ("det0.1", 5, "hann", "200-8k")  # filled in after looking at the sweep


def load(model, room, tag=None):
    d = np.load(readings_path(model, room, tag))
    assert d["done"].all(), f"{model} {room} {tag}: unfinished run"
    return d["itd_steps"].astype(np.float64) * float(d["step_us"]), d["headings"], d["onsets"]


def rel_index(headings):
    """(n_headings, 40) relative direction of each cell."""
    return (np.arange(N_DIR)[None, :] - np.asarray(headings)[:, None]) % N_DIR


def score(rv, ef, headings, table):
    """rv: (H, 40, K) readings; ef: (1, 40, K2) echo-free readings of the same setting."""
    ref = np.median(ef[0], axis=1)  # (40,) by relative direction
    r = ref[rel_index(headings)]  # (H, 40)
    err = rv - r[..., None]
    side = np.abs(r) > SAMPLE_US
    wrong = (np.sign(rv) != np.sign(r)[..., None]) & side[..., None]
    med = np.median(rv, axis=2)
    ef_err = ef[0] - ref[:, None]
    t = table[rel_index(headings)]
    out = {
        "med_abs_us": float(np.median(np.abs(err))),
        "gt1s": float((np.abs(err) > SAMPLE_US).mean()),
        "gt100": float((np.abs(err) > 100).mean()),
        "wrong_side": float(wrong.sum() / (side.sum() * rv.shape[2])),
        "scatter_us": float(np.median(rv.std(axis=2))),
        "at6_cells": float((np.abs(med - r) <= SAMPLE_US).mean()),
        "at6_wrong_cells": int(((med * np.sign(r) < -SAMPLE_US) & side).sum()),
        "ef_gt1s": float((np.abs(ef_err) > SAMPLE_US).mean()),
        "ef_gt100": float((np.abs(ef_err) > 100).mean()),
        "ref_vs_broadband_table_max_us": float(np.abs(ref - table).max()),
        "vs_table_med_abs_us": float(np.median(np.abs(rv - t[..., None]))),
        "vs_table_at6_cells": float((np.abs(med - t) <= SAMPLE_US).mean()),
    }
    return out, med, r


def onset_stats(onsets, headings, model):
    arr = json.load(open(OUT / "c_arrival.json"))[model]
    true_on = np.minimum(arr["onset_L_by_direction"], arr["onset_R_by_direction"])  # by rel dir
    t = np.asarray(true_on)[rel_index(headings)]  # (H, 40)
    out = {}
    for i, f in enumerate(THRESHOLDS):
        d = onsets[..., i] - t[..., None]  # window start minus true direct-sound onset (samples)
        out[f"det{f}"] = {"median_start_minus_true_onset_samples": float(np.median(d)),
                          "frac_start_after_onset_by_more_than_1ms": float((d > 48).mean()),
                          "frac_start_before_onset_by_more_than_1ms": float((d < -48).mean()),
                          "p95_abs_samples": float(np.percentile(np.abs(d), 95))}
    return out


if __name__ == "__main__":
    tables = {m: np.load(OUT / f"a_echo_free_{m}_table_us.npy")[0] for m in ("head", "points")}
    summary = {"settings_order": ["placement", "length_ms", "taper", "band"], "lags_us": LAGS_US,
               "tag": TAG, "rows": [], "onset_detector": {}}
    recommended = {}
    for model in ("head", "points"):
        rv, hd, on = load(model, "reverb", TAG)
        ef, _, _ = load(model, "echo-free", TAG)
        summary["onset_detector"][model] = onset_stats(on, hd, model)
        for si, s in enumerate(SETTINGS):
            for li, lag in enumerate(LAGS_US):
                row, med, r = score(rv[..., si, li], ef[..., si, li], hd, tables[model])
                row0, _, _ = score(rv[hd == 0][..., si, li] if 0 in hd else rv[:1, ..., si, li],
                                   ef[..., si, li], hd[hd == 0] if 0 in hd else hd[:1], tables[model])
                row.update({"model": model, "placement": s[0], "length_ms": s[1], "taper": s[2],
                            "band": s[3], "lag_us": lag, "n_headings": int(len(hd)),
                            "heading0_gt1s": row0["gt1s"], "heading0_at6_cells": row0["at6_cells"]})
                summary["rows"].append(row)
                if s == RECOMMENDED:
                    recommended[f"{model}_lag{int(lag)}_cell_median_us"] = med.astype(np.float32)
                    recommended[f"{model}_lag{int(lag)}_reference_us"] = r.astype(np.float32)
    name = "c_summary" + (f"_{TAG}" if TAG else "") + ".json"
    json.dump(summary, open(OUT / name, "w"), indent=0)
    if TAG is None:
        np.savez_compressed(OUT / "c_recommended_cells.npz", setting=np.array("|".join(map(str, RECOMMENDED))),
                            **recommended)

    def show(model, lag, pred):
        print(f"\n== {model}, lag +/-{lag:.0f} us ==")
        print(f"{'setting':32s} med  >1s   >100  wrong scat  AT6cells wrongcells | echo-free >1s >100 | h0 AT6")
        for r in summary["rows"]:
            if r["model"] == model and r["lag_us"] == lag and pred(r):
                print(f"{r['placement']+'/'+str(r['length_ms'])+'/'+r['taper']+'/'+r['band']:32s}"
                      f"{r['med_abs_us']:4.1f} {r['gt1s']:.3f} {r['gt100']:.3f} {r['wrong_side']:.3f} "
                      f"{r['scatter_us']:5.1f} {r['at6_cells']:.3f}    {r['at6_wrong_cells']:3d}       | "
                      f"{r['ef_gt1s']:.3f} {r['ef_gt100']:.3f}     | {r['heading0_at6_cells']:.3f}")

    core = lambda r: r["taper"] == "hard" and r["band"] == "all"  # noqa: E731
    for model, lag in (("head", LAG_HEAD_US), ("points", LAGS_US[1]), ("points", LAG_HEAD_US)):
        show(model, lag, core)
        show(model, lag, lambda r: r["length_ms"] in (3, 5, 8, 10, 15) and r["placement"] in ("known", "det0.1", "det0.25")
             and not core(r))
    print(json.dumps(summary["onset_detector"], indent=1))
