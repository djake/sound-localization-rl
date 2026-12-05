"""Check script for the room_recheck spike (plain asserts; pytest is not installed).

    .venv/bin/python spikes/room_recheck/check.py            # everything (about 2 minutes)
    .venv/bin/python spikes/room_recheck/check.py --skip-at12  # skip the four small table builds

Needs the two tables in .cache/room_recheck/ (see RESULTS.md). Prints the measured number for
every check and writes results/checks.json. Test IDs are those of spec.md section 6.
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from rules import Check, NoMemory, Oracle, run_episode  # noqa: E402
from soundloc import config, grid, table_builder  # noqa: E402
from soundloc.env import FormulaFrontEnd, SoundEnv  # noqa: E402
from soundloc.itd import estimate_itd_us, formula_itd_us  # noqa: E402
from soundloc.seeding import agent_rng, episode_draws  # noqa: E402
from soundloc.table import META_KEYS, load_table  # noqa: E402

TABLE_DIR = REPO / ".cache" / "room_recheck"
SAMPLE_US = 1e6 / 48000
B, C = 0.18, 343.0
ENV_CFG = {"sigma_us": 0.0, "step_limit": 50, "declare_scale": 1000.0, "step_cost": 1.0, "train_start_rule": "uniform"}
RESULTS = {}


def report(test_id, text, **numbers):
    RESULTS[test_id] = {"result": "pass", "summary": text, **numbers}
    print(f"PASS {test_id}: {text}", flush=True)


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return str(e) or True
    return False


def formula_grid(n=40):
    return np.array([[formula_itd_us(s, h, B, C) for s in range(n)] for h in range(n)])


def env_with(front_end, **over):
    return SoundEnv(front_end, {**ENV_CFG, **over}, seed=7, eval_seed=20261116)


def start_env_at(env, heading_idx, source_idx):
    """Finds a training episode that starts in the given cell (training starts are a, b of the draws)."""
    for ep in range(200000):
        d = episode_draws(env.seed, "train", ep, env.step_limit)
        if d.a == heading_idx and d.b == source_idx:
            return ep
    raise AssertionError("no such start found")


# ---------------------------------------------------------------- grid and seeding
def at2_at7():
    n = 40
    for i in range(n):
        assert grid.deg_to_idx(math.degrees(grid.idx_to_rad(i))) == i
        assert grid.deg_to_idx(grid.idx_to_deg(i)) == i
    assert grid.deg_to_idx(360) == 0 and grid.deg_to_idx(-9) == 39
    assert raises(ValueError, grid.deg_to_idx, 4.5) and raises(ValueError, grid.error_steps, 40, 0)
    for i in range(n):
        for j in range(n):
            d = min(abs(i - j), n - abs(i - j))
            assert grid.error_steps(i, j) == d == grid.error_steps(j, i)
            assert abs(math.degrees(grid.error_rad(i, j)) - 9 * d) < 1e-9
            s = grid.signed_steps(j, i)  # source j, heading i
            assert -19 <= s <= 20 and (s == 20) == ((j - i) % n == 20)
            assert grid.wrap_idx(i + s) == j and abs(s) == d
            after = grid.signed_steps(j, grid.apply_action(i, grid.TURN_LEFT))
            assert after == (20 if s == -19 else s - 1)
    assert all(grid.signed_steps(s, 0) > 0 for s in range(1, 20))
    assert all(grid.signed_steps(s, 0) < 0 for s in range(21, 40))
    assert grid.apply_action(39, 0) == 0 and grid.apply_action(0, 1) == 39
    assert grid.apply_action(5, 2) == 5 and grid.apply_action(5, 3) == 5
    report("AT2", "index/degree/radian round trips and all 1,600 wrapped distances correct")
    report("AT7", "signed_steps, error_steps and apply_action follow the sign convention for all 1,600 pairs")


def at8_at9():
    d1, d2 = episode_draws(7, "train", 3, 50), episode_draws(7, "train", 3, 50)
    assert (d1.a, d1.b) == (d2.a, d2.b) and np.array_equal(d1.u, d2.u) and np.array_equal(d1.z, d2.z)
    for other in (episode_draws(8, "train", 3, 50), episode_draws(7, "val", 3, 50), episode_draws(7, "train", 4, 50)):
        assert not np.array_equal(other.u, d1.u)
    episode_draws(7, "train", 5, 50)
    rng = agent_rng(7)
    rng.random(1000)
    d3 = episode_draws(7, "train", 3, 50)
    assert np.array_equal(d3.u, d1.u) and np.array_equal(d3.z, d1.z)
    assert len(d1.u) == 51 and len(d1.z) == 51 and d1.u.min() >= 0 and d1.u.max() < 1
    # AT8.6: values recorded on 2026-11-17 with numpy 2.5.4 (this spike's first run).
    ref = episode_draws(20261116, "test", 0, 50)
    got = (ref.a, ref.b, float(ref.u[0]), float(ref.z[0]), float(ref.u[50]), float(ref.z[50]))
    expected = REFERENCE_DRAWS
    if expected is not None:
        assert got[:2] == expected[:2] and np.allclose(got[2:], expected[2:], rtol=0, atol=1e-15), got
    report("AT8", "episode draws repeat, depend on seed/split/episode, keep no state, ignore the agent stream",
           reference_draws_seed20261116_test_ep0=got)
    for split in ("val", "test"):
        env = env_with(FormulaFrontEnd(B, C))
        for block in (0, 40, 4000):
            dirs, heads = [], []
            for ep in range(block, block + 40):
                env.reset(split, ep)
                h = env.hidden_state()
                dirs.append(grid.relative_idx(h.source_idx, h.heading_idx))
                heads.append(h.heading_idx)
            assert sorted(dirs) == list(range(40)) and len(set(heads)) > 1
            assert dirs == list(range(40))  # the starting direction is episode_idx mod 40
    report("AT9", "val and test: every block of 40 episodes covers each starting direction once; headings vary")


REFERENCE_DRAWS = (29, 38, 0.9827150184347255, 0.3405990927036164, 0.5455500156714012, -0.2106153115492673)


def at3_partial():
    fe = load_table(TABLE_DIR / "r0__white50__points.npz")
    acts = [0, 0, 2, 1, 2, 2, 0, 1, 1, 2]
    runs = []
    for _ in range(2):
        env = env_with(fe, sigma_us=20.0)
        obs = [env.reset("train", 11)]
        for a in acts:
            obs.append(env.step(a)[0])
        runs.append(obs)
    assert runs[0] == runs[1]
    e1, e2 = env_with(fe, sigma_us=20.0), env_with(fe, sigma_us=20.0)
    for ep in range(50):  # two different rules see the same starts
        e1.reset("val", ep), e2.reset("val", ep)
        assert e1.hidden_state()[:2] == e2.hidden_state()[:2]
    e3 = SoundEnv(fe, {**ENV_CFG, "sigma_us": 20.0}, seed=8, eval_seed=20261116)
    starts7 = [(e1.reset("train", ep), e1.hidden_state()[:2])[1] for ep in range(20)]
    starts8 = [(e3.reset("train", ep), e3.hidden_state()[:2])[1] for ep in range(20)]
    assert starts7 != starts8
    report("AT3 (environment part)", "same seed, episode and actions give identical readings; a new seed changes the starts")


# ---------------------------------------------------------------- ITD function
def at10_at11():
    rng = np.random.default_rng(10)
    x = rng.standard_normal(4800)
    X, f = np.fft.rfft(x), np.fft.rfftfreq(4800, 1 / 48000)
    errs = {}
    for d in (0.0, 100.0, 123.4, -371.0, 500.0):
        y = np.fft.irfft(X * np.exp(-2j * np.pi * f * d * 1e-6), 4800)
        est = estimate_itd_us(x, y, 48000, 525)
        errs[d] = est - d
        assert abs(est - d) < 1.0 and (d == 0 or np.sign(est) == np.sign(d))
    worst = max(abs(e) for e in errs.values())
    report("AT10", f"known delays recovered, largest error {worst:.3f} us (limit 1 us)", errors_us=errs)
    y = -np.fft.irfft(X * np.exp(-2j * np.pi * f * 200e-6), 4800)
    est = estimate_itd_us(x, y, 48000, 525)
    assert abs(est - 200) > 5
    report("AT11", f"inverted copy delayed 200 us reads {est:.1f} us, not 200 (negative peak ignored)", estimate_us=est)
    assert raises(ValueError, estimate_itd_us, x, x[:-1], 48000, 525)
    assert raises(ValueError, estimate_itd_us, [], [], 48000, 525)
    assert raises(ValueError, estimate_itd_us, np.zeros(10), np.ones(10), 48000, 525)
    t0 = time.perf_counter()
    for _ in range(200):
        estimate_itd_us(x, y, 48000, 525)
    RESULTS["itd_function_ms_per_call"] = (time.perf_counter() - t0) / 200 * 1e3


# ---------------------------------------------------------------- tables
def table_checks():
    an = load_table(TABLE_DIR / "anechoic__white50__points.npz")
    r0 = load_table(TABLE_DIR / "r0__white50__points.npz")
    F = formula_grid()
    an_mean = an.itd_us.astype(float).mean(axis=2)

    # AT1
    err = np.abs(an_mean - F)
    h, s = np.unravel_index(err.argmax(), err.shape)
    assert err.max() < SAMPLE_US
    spread = float(an.itd_us.astype(float).std(axis=2).max())
    report("AT1", f"echo-free table vs formula: largest error {err.max():.2f} us at relative direction "
           f"{grid.signed_steps(int(s), int(h)) * 9} deg (limit 20.8 us; 2 us target "
           f"{'met' if err.max() < 2 else 'NOT met'}); mean error {err.mean():.2f} us; "
           f"largest burst-to-burst spread in a cell {spread:.3f} us",
           max_err_us=float(err.max()), mean_err_us=float(err.mean()), max_cell_std_us=spread)

    # AT4
    rel = (np.arange(40)[None, :] - np.arange(40)[:, None]) % 40
    disagreement = max(float(np.ptp(an_mean[rel == r])) for r in range(40))
    assert disagreement < 2.0
    report("AT4", f"echo-free cells with the same relative direction agree within {disagreement:.4f} us (limit 2 us)",
           max_disagreement_us=disagreement)

    # AT6
    r0f = r0.itd_us.astype(float)
    med = np.median(r0f, axis=2)
    dev = med - an_mean
    frac = float(np.mean(np.abs(dev) <= SAMPLE_US))
    wrong_side = (np.sign(med) != np.sign(an_mean)) & (np.abs(med) > SAMPLE_US) & (np.abs(an_mean) > 1e-6)
    order = np.argsort(-np.abs(dev).ravel())[:8]
    worst = []
    for i in order:
        hh, ss = np.unravel_index(i, dev.shape)
        worst.append({"heading_idx": int(hh), "source_idx": int(ss),
                      "relative_deg": grid.signed_steps(int(ss), int(hh)) * 9,
                      "echo_free_us": round(float(an_mean[hh, ss]), 1), "r0_median_us": round(float(med[hh, ss]), 1),
                      "deviation_us": round(float(dev[hh, ss]), 1)})
    assert frac >= 0.95 and not wrong_side.any()
    report("AT6", f"R0 cell medians within 1 sample of echo-free: {frac * 100:.2f}% of cells (limit 95%); "
           f"largest deviation {np.abs(dev).max():.1f} us; cells on the wrong side of zero by more than 1 sample: "
           f"{int(wrong_side.sum())}",
           fraction_within_1_sample=frac, max_abs_dev_us=float(np.abs(dev).max()),
           median_abs_dev_us=float(np.median(np.abs(dev))), rms_dev_us=float(np.sqrt(np.mean(dev**2))),
           within_cell_std_us_median=float(np.median(r0f.std(axis=2))),
           within_cell_std_us_max=float(r0f.std(axis=2).max()),
           frac_readings_off_by_more_than_1_sample=float(np.mean(np.abs(r0f - an_mean[:, :, None]) > SAMPLE_US)),
           worst_cells=worst)

    # AT13
    for t in (an, r0):
        lim = t.meta["max_lag_us"] + 1.0
        assert t.itd_us.dtype == np.float32 and t.itd_us.shape == (40, 40, 200)
        assert np.isfinite(t.itd_us).all() and np.abs(t.itd_us).max() <= lim
        assert all(k in t.meta for k in META_KEYS)
        assert t.reading_us(3, 5, 0.0) == float(t.itd_us[3, 5, 0])
        assert t.reading_us(3, 5, np.nextafter(1.0, 0.0)) == float(t.itd_us[3, 5, 199])
    assert an.meta["rt60_measured_s"] is None and r0.meta["rt60_measured_s"] > 0
    tmp = TABLE_DIR / "tmp_at13"
    tmp.mkdir(exist_ok=True)
    meta = dict(r0.meta)
    np.savez(tmp / "a.npz", itd_us=r0.itd_us)
    np.savez(tmp / "b.npz", itd_us=r0.itd_us[:, :39], meta_json=np.array(json.dumps(meta)))
    np.savez(tmp / "c.npz", itd_us=r0.itd_us, meta_json=np.array(json.dumps({**meta, "schema_version": 2})))
    np.savez(tmp / "d.npz", itd_us=r0.itd_us.astype(np.float64), meta_json=np.array(json.dumps(meta)))
    msgs = [raises(ValueError, load_table, tmp / f"{x}.npz") for x in "abcd"]
    assert all(msgs), msgs
    shutil.rmtree(tmp)
    report("AT13", f"both tables: float32 (40, 40, 200), finite, largest |ITD| {np.abs(r0.itd_us).max():.2f} us "
           f"(lag limit {r0.meta['max_lag_us']:.2f} us), metadata complete, loader rejects 4 broken files",
           r0_max_abs_us=float(np.abs(r0.itd_us).max()), anechoic_max_abs_us=float(np.abs(an.itd_us).max()),
           r0_rt60_measured_s=r0.meta["rt60_measured_s"], r0_sha256=r0.sha256, anechoic_sha256=an.sha256)
    return an, r0


def at12():
    cfg = config.thaw(config.load_table_config(HERE / "configs" / "r0__white50__points.toml"))
    cfg["table_id"] = "at12_small"
    cfg["room"]["rt60_target_s"] = 0.2
    cfg["build"]["readings_per_cell"] = 8
    t0 = time.perf_counter()
    a, meta_a = table_builder.build_table(cfg, jobs=1)
    t1 = time.perf_counter() - t0
    b, meta_b = table_builder.build_table(cfg, jobs=1)
    c, meta_c = table_builder.build_table(cfg, jobs=3)
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["build"]["seed"] = 139
    d, _ = table_builder.build_table(cfg2, jobs=3)
    assert np.array_equal(a, b) and np.array_equal(a, c)
    strip = lambda m: {k: v for k, v in m.items() if k != "created_utc"}  # noqa: E731
    assert strip(meta_a) == strip(meta_b) == strip(meta_c)
    changed = float(np.mean(a != d))
    assert changed > 0
    report("AT12", f"small table (RT60 0.2 s, 8 readings per cell): two builds identical, 1 worker = 3 workers "
           f"(bit for bit, metadata too), new seed changes {changed * 100:.1f}% of readings; one build {t1:.0f} s on 1 worker",
           fraction_changed_by_seed=changed, rt60_measured_s=meta_a["rt60_measured_s"], build_s_one_worker=t1)


def at14():
    config.load_table_config(HERE / "configs" / "r0__white50__points.toml")
    run = config.load_run_config(HERE / "configs" / "run_example.toml")
    good = config.thaw(config.load_table_config(HERE / "configs" / "r0__white50__points.toml"))
    bad = json.loads(json.dumps(good))
    bad["room"]["colour"] = "red"
    m1 = raises(ValueError, config.validate_table_config, bad)
    bad = json.loads(json.dumps(good))
    del bad["build"]["seed"]
    m2 = raises(ValueError, config.validate_table_config, bad)
    assert m1 and "colour" in m1 and m2 and "seed" in m2
    def modify():
        run["env"]["sigma_us"] = 1.0

    assert raises(TypeError, modify)
    report("AT14", "example configs load; unknown and missing keys are named in the error; loaded config is read-only")


# ---------------------------------------------------------------- environment
def at15_to_at18(r0):
    fe = FormulaFrontEnd(B, C)
    F = formula_grid()
    env = env_with(fe)
    oracle_returns, now_returns, exact_oracle, exact_now = [], [], True, 0.0
    # Every one of the 1,600 start cells, reached through training episodes.
    seen = {}
    ep = 0
    while len(seen) < 1600:
        d = episode_draws(7, "train", ep, 50)
        seen.setdefault((d.a, d.b), ep)
        ep += 1
    for (h, s), ep in sorted(seen.items()):
        d0 = grid.error_steps(s, h)
        n_act, _, err, ret = run_episode(env, Oracle(), "train", ep)
        exact_oracle &= ret == 1000.0 - (d0 + 1) and n_act == d0 + 1 and err == 0
        oracle_returns.append(ret)
        env.reset("train", ep)
        _, r, done = env.step(3)
        exact_now = max(exact_now, abs(r - (1000.0 * (1 - d0 / 20) - 1)))
        assert done
        now_returns.append(r)
    assert exact_oracle and exact_now < 1e-9
    assert abs(np.mean(oracle_returns) - 989) < 1e-9 and abs(np.mean(now_returns) - 499) < 1e-9
    env.reset("train", 0)
    total = 0.0
    for i in range(50):
        obs, r, done = env.step(2)
        total += r
        assert done == (i == 49) and (obs is None) == (i == 49)
    assert total == -50.0
    ep = seen[(4, 5)]
    env.reset("train", ep)
    assert env.step(3)[1] == 949.0
    report("AT15", f"oracle return exactly 1000 - (d + 1) from all 1,600 start cells, mean {np.mean(oracle_returns):.4f}; "
           f"declare at once mean {np.mean(now_returns):.4f} (largest rounding difference from the closed form "
           f"{exact_now:.1e}); 50 listens return -50; one step off returns 949",
           oracle_mean=float(np.mean(oracle_returns)), declare_now_mean=float(np.mean(now_returns)))

    # AT16
    for (h, s), ep in list(sorted(seen.items()))[::37]:
        o0 = env.reset("train", ep)
        assert o0 == F[h, s]
        o1, r, done = env.step(0)
        assert o1 == F[(h + 1) % 40, s]
        o2 = env.step(2)[0]
        assert o2 == F[(h + 1) % 40, s]
        o3 = env.step(1)[0]
        assert o3 == F[h, s]
        out = env.step(1)
        assert len(out) == 3 and out[0] == F[(h - 1) % 40, s] and out[1] == -1.0 and out[2] is False
    tenv = env_with(r0)
    for ep in range(30):
        o = tenv.reset("test", ep)
        d = episode_draws(20261116, "test", ep, 50)
        for t, a in enumerate([0, 2, 1, 1, 2], start=1):
            hs = tenv.hidden_state()
            assert o == hs.reading_us == float(r0.itd_us[hs.heading_idx, hs.source_idx, int(d.u[t - 1] * 200)])
            o = tenv.step(a)[0]
    report("AT16", "readings follow actions: initial, left, right and listen read the right cell; table reading at "
           "step t is itd_us[heading][source][floor(u[t] * K)]")

    # AT17
    acts = [0, 2, 2, 1, 0, 0, 2]
    obs = {}
    for sig in (0.0, 20.0, 40.0):
        e = env_with(fe, sigma_us=sig)
        o = [e.reset("train", 5)] + [e.step(a)[0] for a in acts]
        obs[sig] = np.array(o)
    # "Exactly twice" does not hold in floating point (the reading is added before the subtraction),
    # so the check is to 1e-9 us and the largest difference is reported.
    twice_gap = float(np.abs((obs[40.0] - obs[0.0]) - 2 * (obs[20.0] - obs[0.0])).max())
    assert twice_gap < 1e-9
    e = env_with(fe, sigma_us=20.0)
    diffs = np.empty(20000)
    for ep in range(20000):
        o = e.reset("train", ep)
        hs = e.hidden_state()
        diffs[ep] = o - F[hs.heading_idx, hs.source_idx]
    assert abs(diffs.mean()) < 1.0 and abs(diffs.std() / 20 - 1) < 0.05
    report("AT17", f"noise at sigma 40 is twice the noise at sigma 20 to within {twice_gap:.1e} us (not bit-exact); over 20,000 training episodes at "
           f"sigma 20 the initial noise has mean {diffs.mean():.3f} us and standard deviation {diffs.std():.3f} us",
           noise_mean_us=float(diffs.mean()), noise_std_us=float(diffs.std()), twice_gap_us=twice_gap)

    # AT18
    e = env_with(fe)
    assert raises(RuntimeError, e.step, 0)
    e.reset("train", 0)
    assert raises(ValueError, e.step, 4) and raises(ValueError, e.step, -1)
    e.step(3)
    assert raises(RuntimeError, e.step, 0)
    for bad in ({"sigma_us": -1.0}, {"step_limit": 0}, {"declare_scale": 0.0}, {"step_cost": -1.0},
                {"train_start_rule": "centered"}):
        assert raises(ValueError, env_with, fe, **bad), bad
    report("AT18", "bad actions raise ValueError; step before reset or after the end raises RuntimeError; "
           "5 invalid settings raise ValueError")

    # declare_scale 100 through the environment equals the recomputed return
    e100 = env_with(r0, sigma_us=40.0, declare_scale=100.0)
    for ep in range(400):
        n_act, _, err, ret = run_episode(e100, Check(2), "test", ep)
        assert abs(ret - ((100.0 * (1 - err / 20) if err >= 0 else 0.0) - n_act)) < 1e-9
    report("reward 100", "400 episodes run with declare_scale 100 give the return recomputed from (error, actions)")


def env_speed(r0):
    out = {}
    env = env_with(r0, sigma_us=20.0)
    for label, rule in (("check rule, sigma 20", Check(1)), ("no-memory rule, sigma 20", NoMemory())):
        steps, t0 = 0, time.perf_counter()
        for ep in range(20000):
            steps += run_episode(env, rule, "test", ep)[0]
        dt = time.perf_counter() - t0
        out[label] = {"env_steps_per_s": steps / dt, "episodes_per_s": 20000 / dt, "mean_actions": steps / 20000}
    steps, t0 = 0, time.perf_counter()
    for ep in range(4000):  # 50 listens: 49 readings per episode, so reset cost is spread thin
        env.reset("test", ep)
        for _ in range(50):
            env.step(2)
        steps += 50
    dt = time.perf_counter() - t0
    out["50 listens per episode (env only, no rule)"] = {"env_steps_per_s": steps / dt, "episodes_per_s": 4000 / dt}
    t0 = time.perf_counter()
    for ep in range(20000):
        env.reset("test", ep)
    out["reset_only_us_per_call"] = (time.perf_counter() - t0) / 20000 * 1e6
    RESULTS["env_speed_table_front_end"] = out
    print("SPEED (table front end, one process): "
          + "; ".join(f"{k}: {v['env_steps_per_s']:,.0f} steps/s" for k, v in out.items() if isinstance(v, dict))
          + f"; reset alone {out['reset_only_us_per_call']:.1f} us", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-at12", action="store_true")
    args = ap.parse_args()
    at2_at7()
    at8_at9()
    at10_at11()
    an, r0 = table_checks()
    at3_partial()
    at14()
    at15_to_at18(r0)
    env_speed(r0)
    if not args.skip_at12:
        at12()
    for name in ("r0__white50__points", "anechoic__white50__points"):
        tp = TABLE_DIR / f"{name}.timing.json"
        if tp.exists():
            RESULTS[f"build_timing__{name}"] = json.loads(tp.read_text())
    (HERE / "results" / "checks.json").write_text(json.dumps(RESULTS, indent=2, default=float))
    print(f"all checks passed; wrote {HERE / 'results' / 'checks.json'}")


if __name__ == "__main__":
    main()
