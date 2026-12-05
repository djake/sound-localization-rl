"""Quick re-verification of the spike's key claims (plain asserts, ~2-3 min). From the repo root:

    .venv/bin/python spikes/ild_window/check.py

1. The window ILDs are recomputed correctly: for sample cells, an independent per-burst
   implementation (scipy fftconvolve + the pilot's own onset detector and estimator, imported
   from spikes/head_ild_pilot/common.py) reproduces the stored w5 / w20 / w50 / w100 values.
2. ITD is untouched: every front end serves the pilot's stored itd_us bit for bit.
3. Seeding is reproducible: same bursts from the per-cell generator; same episodes; a short
   training run repeated gives an identical Q table.
4. Headline numbers reproduce: ILD at 90 deg per room/window; one rule cell; one full
   400k-episode learning run (per-room returns equal to the stored run exactly).
5. Truncation: 20/50 ms windows never need response samples past 100 ms.
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_w import (ALL_TABLES, CACHE, EVAL_ROOMS, PILOT, RESULTS, WIN, by_rel, cell_rng,  # noqa: E402
                      load_ild, load_pilot, pilot_table_path, window_path)

T0 = time.perf_counter()


def pilot_common():
    spec = importlib.util.spec_from_file_location("pilot_common", PILOT / "common.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def check_windows():
    from scipy.signal import fftconvolve
    pc = pilot_common()
    rng = np.random.default_rng(5)
    nmax = 0.0
    for name in ("echo_free", "T1", "T4", "H3"):
        ti = ALL_TABLES.index(name)
        rirs = np.load(pilot_table_path(name))["rirs"]
        W = np.load(window_path(name))
        st5 = np.load(pilot_table_path(name))["ild_db"]
        for _ in range(3):
            h, s = int(rng.integers(40)), int(rng.integers(40))
            g = cell_rng(ti, h, s)
            hl, hr = rirs[h, s, 0].astype(float), rirs[h, s, 1].astype(float)
            for k in range(200):
                b = g.standard_normal(2400)
                if k % 37:
                    continue                      # keep the stream in step; check every 37th burst
                xl, xr = fftconvolve(b, hl), fftconvolve(b, hr)       # full length 7199
                on = pc.detect_onset(xl[:WIN], xr[:WIN])
                _, ild5, _ = pc.estimate(xl[:WIN], xr[:WIN])
                assert abs(ild5 - st5[h, s, k]) < 1e-3, (name, h, s, k)
                for wk, w in (("w20", 960), ("w50", 2400), ("w100", 4800)):
                    v = 10 * np.log10(np.sum(xl[on:on + w] ** 2) / np.sum(xr[on:on + w] ** 2))
                    nmax = max(nmax, abs(v - W[f"ild_{wk}"][h, s, k]))
                    assert abs(v - W[f"ild_{wk}"][h, s, k]) < 1e-3, (name, wk, h, s, k, v)
    print(f"1. windows recomputed independently: max |diff| {nmax:.2e} dB (12 cells x 6 bursts x 3 windows, + 5 ms vs stored)")


def check_itd_and_settings():
    from frontends import frontend
    for w in ("w5", "w20", "w50", "w100"):
        fe = frontend(w)
        for n in ALL_TABLES:
            itd, ild5 = load_pilot(n)
            assert np.array_equal(fe.itd[n], itd.astype(np.float64)), (w, n)
            assert np.array_equal(fe.ild[n], load_ild(n, w).astype(np.float64))
            if w == "w5":
                assert np.array_equal(fe.ild[n], ild5.astype(np.float64))
    print("2. ITD in every front end == pilot itd_us (bit for bit); w5 ILD == pilot ild_db")


def check_seeding():
    a = cell_rng(3, 5, 7).standard_normal((200, 2400))
    assert np.array_equal(a, cell_rng(3, 5, 7).standard_normal((200, 2400)))
    g = cell_rng(3, 5, 7)
    seq = np.stack([g.standard_normal(2400) for _ in range(200)])
    assert np.array_equal(a, seq), "block draw == the pilot's sequential draws"
    from frontends import frontend, window_settings
    from scaffold.env import SoundEnv
    from scaffold.seeding import agent_rng
    from scaffold.states import make_state_builder
    from scaffold import harness
    from throwaway_algorithms.tabular_td import TabularTD
    edge, ratio = window_settings()["w50"]
    qs = []
    for _ in range(2):
        env = SoundEnv(frontend("w50"), ["T1", "T2", "T3", "T4"], sigma_itd_us=80, sigma_ild_db=ratio * 80, seed=3,
                       eval_seed=20261116)
        ag = TabularTD(make_state_builder("BI", edge), "q", agent_rng(3), alpha_start=0.01, alpha_end=0.001,
                       eps_start=0.1, eps_end=0.01, q_init=1000.0, decay_episodes=200000)
        harness.train(env, ag, 10000, 5000, 200)
        qs.append(ag.Q)
    assert qs[0] == qs[1]
    print("3. seeding: block bursts == sequential pilot bursts; repeated 10k-episode training gives an identical Q table")


def check_headlines():
    S = json.load(open(RESULTS / "windows_summary.json"))
    for w in ("w5", "w20", "w50", "w100"):
        for n in ALL_TABLES:
            rel = np.median(by_rel(np.median(load_ild(n, w).astype(np.float64), axis=2)), axis=0)
            assert abs(rel[10] - S["windows"][w]["rooms"][n]["ild_at90_db"]) < 0.006, (w, n)
    tr = S["truncation"]
    for n in ALL_TABLES:
        assert tr[n]["max_window_end_samples"]["w20"] <= WIN and tr[n]["max_window_end_samples"]["w50"] <= WIN
        assert tr[n]["w100"]["ild_bias_flat_max_abs_db"] < 0.01
    print("4a. ILD at 90 deg per room/window reproduces; 20/50 ms windows end before sample 4800; "
          "100 ms truncation bias < 0.01 dB in every cell")
    # one rule cell
    import run_rules
    from frontends import window_settings
    edge, ratio = window_settings()["w100"]
    _, _, _, out, _, _ = run_rules.task(("w100", "T4", 80, 40000, edge, ratio))
    R = json.load(open(RESULTS / "rules_summary.json"))
    for rule in ("both_cues", "both_tiebreak"):
        assert out[rule]["return_1000"] == R["cells"]["w100|T4|80"][rule]["return_1000"], rule
    print(f"4b. rules: w100 / T4 / sigma 80 both_tiebreak {out['both_tiebreak']['return_1000']:.2f} reproduces exactly")
    # one full learning run, recomputed in memory and compared with the stored JSON
    import run_learning
    spec = [s for s in run_learning.specs_for("main", 8) if s["name"] == "main_BI_w50_sarsa_s80_seed0"][0]
    stored = json.load(open(CACHE / "learn" / (spec["name"] + ".json")))
    spec = dict(spec, name="_check_tmp_" + spec["name"])
    tmp = CACHE / "learn" / (spec["name"] + ".json")
    if tmp.exists():
        tmp.unlink()
    run_learning.run(spec)
    new = json.load(open(tmp))
    tmp.unlink()
    for r in EVAL_ROOMS:
        assert new["final"][r]["return_1000"] == stored["final"][r]["return_1000"], r
    print("4c. learning: main_BI_w50_sarsa_s80_seed0 retrained (400k episodes): per-room returns identical, e.g. "
          + ", ".join(f"{r} {new['final'][r]['return_1000']:.1f}" for r in ("echo_free", "T1", "T4")))


if __name__ == "__main__":
    check_windows()
    check_itd_and_settings()
    check_seeding()
    check_headlines()
    print(f"all checks passed in {time.perf_counter() - T0:.0f} s")
