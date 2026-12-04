"""Plain-assert checks for the scaffolding (pytest is not installed).

Run from the repo root:
    .venv/bin/python spikes/learning_pilot/check.py

Covers, where they apply to a formula-only environment: AT2, AT3, AT7, AT8
(except the recorded-values item, which is recorded here for the first time),
AT9, AT15, AT16 (items 1-4), AT17, AT18, plus the state builders, the
hand-written rules and the agent interface.
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from scaffold import grid, states  # noqa: E402
from scaffold.env import SoundEnv, EnvConfig, FormulaFrontEnd, formula_itd_us  # noqa: E402
from scaffold.seeding import episode_draws, agent_rng  # noqa: E402
from scaffold.baselines import (NoMemoryRule, CheckRule, RandomRule, DeclareNowRule,  # noqa: E402
                                ListenForeverRule)
from scaffold import harness  # noqa: E402

EVAL_SEED = 20261116
N = 40
PASSED = []


def ok(name):
    PASSED.append(name)
    print(f"  ok  {name}")


def make_env(sigma=0.0, seed=7, eval_seed=EVAL_SEED, **kw):
    return SoundEnv(FormulaFrontEnd(), EnvConfig(sigma_us=sigma, **kw), seed, eval_seed)


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    except Exception as e:  # wrong type
        raise AssertionError(f"expected {exc.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc.__name__}, nothing raised")


def find_train_episode(env, heading, source, limit=200000):
    """Training starts are random, so search for an episode with a wanted start cell."""
    for k in range(limit):
        d = episode_draws(env.seed, "train", k, env.cfg.step_limit, N)
        if d.a == heading and d.b == source:
            return k
    raise AssertionError("start cell not found")


# ---------------------------------------------------------------- grid
def check_at2_at7():
    for i in range(N):
        assert grid.deg_to_idx(math.degrees(grid.idx_to_rad(i))) == i
        assert grid.deg_to_idx(grid.idx_to_deg(i)) == i
    assert grid.deg_to_idx(360) == 0 and grid.deg_to_idx(-9) == 39
    raises(ValueError, grid.deg_to_idx, 4.0)
    raises(ValueError, grid.idx_to_deg, 40)
    raises(ValueError, grid.relative_idx, -1, 0)
    assert grid.wrap_idx(40) == 0 and grid.wrap_idx(-1) == 39
    for i in range(N):
        for j in range(N):
            want = min(abs(i - j), N - abs(i - j))
            assert grid.error_steps(i, j) == want == grid.error_steps(j, i)
            assert abs(grid.error_rad(i, j) - math.radians(want * 9)) < 1e-12
            s = grid.signed_steps(j, i)       # source j, heading i
            assert -19 <= s <= 20
            assert (s == 20) == ((j - i) % N == 20)
            assert grid.wrap_idx(i + s) == j
            assert abs(s) == want
    ok("AT2 index/angle round trips and wrapped differences (all 1,600 pairs)")
    assert all(grid.signed_steps(s, 0) > 0 for s in range(1, 20))
    assert all(grid.signed_steps(s, 0) < 0 for s in range(21, 40))
    assert grid.apply_action(39, grid.TURN_LEFT) == 0
    assert grid.apply_action(0, grid.TURN_RIGHT) == 39
    assert grid.apply_action(5, grid.LISTEN) == 5 and grid.apply_action(5, grid.DECLARE) == 5
    for h in range(N):
        for src in range(N):
            before = grid.signed_steps(src, h)
            after = grid.signed_steps(src, grid.apply_action(h, grid.TURN_LEFT))
            assert after == (20 if before == -19 else before - 1)
    ok("AT7 left/right/turning follow the sign convention")
    # Sign of the formula: source to the left gives a positive ITD.
    assert formula_itd_us(0, 10) > 0 and formula_itd_us(0, 30) < 0
    assert abs(formula_itd_us(0, 10) - 0.18 / 343.0 * 1e6) < 1e-9
    assert abs(formula_itd_us(0, 1) - 82.09) < 0.01
    ok("formula sign and size: +524.8 us at 90 deg left, 82.1 us one step off center")


# ---------------------------------------------------------------- seeding
def check_at8_at9():
    d1 = episode_draws(7, "train", 3, 50)
    d2 = episode_draws(7, "train", 3, 50)
    assert d1.a == d2.a and d1.b == d2.b
    assert np.array_equal(d1.u, d2.u) and np.array_equal(d1.z, d2.z)
    for other in (episode_draws(8, "train", 3, 50), episode_draws(7, "val", 3, 50),
                  episode_draws(7, "train", 4, 50)):
        assert not np.array_equal(d1.z, other.z)
    episode_draws(7, "train", 5, 50)
    d3 = episode_draws(7, "train", 3, 50)
    assert np.array_equal(d1.z, d3.z)
    rng = agent_rng(7)
    rng.random(1000)
    d4 = episode_draws(7, "train", 3, 50)
    assert np.array_equal(d1.z, d4.z) and np.array_equal(d1.u, d4.u)
    assert len(d1.u) == 51 and len(d1.z) == 51
    assert (d1.u >= 0).all() and (d1.u < 1).all()
    ok("AT8 items 1-5: episode draws are fixed in advance and stateless")
    print(f"      AT8 item 6, values to record (numpy {np.__version__}): seed 7, train, episode 3 -> "
          f"a={d1.a}, b={d1.b}, u[0]={d1.u[0]:.12f}, z[0]={d1.z[0]:.12f}")
    env = make_env()
    for split in ("val", "test"):
        for block in (0, 40, 960):
            dirs, heads = [], []
            for k in range(block, block + 40):
                env.reset(split, k)
                h = env.hidden_state()
                dirs.append(grid.relative_idx(h["source_idx"], h["heading_idx"]))
                heads.append(h["heading_idx"])
            assert sorted(dirs) == list(range(40))
            assert len(set(heads)) > 1
    ok("AT9 evaluation starts are balanced (val and test)")


# ---------------------------------------------------------------- environment
def check_at15():
    env = make_env(sigma=0.0)
    oracle, now = [], []
    for h in range(N):
        for src in range(N):
            k = find_train_episode(env, h, src)
            d = grid.error_steps(src, h)
            s = grid.signed_steps(src, h)
            # oracle
            env.reset("train", k)
            g = 0.0
            for _ in range(abs(s)):
                obs, r, done = env.step(grid.TURN_LEFT if s > 0 else grid.TURN_RIGHT)
                assert not done and r == -1.0
                g += r
            obs, r, done = env.step(grid.DECLARE)
            g += r
            assert done and obs is None
            assert g == 1000.0 - (d + 1), (h, src, g)
            oracle.append(g)
            # declare at once
            env.reset("train", k)
            obs, r, done = env.step(grid.DECLARE)
            assert done and abs(r - (1000.0 * (1 - d / 20) - 1)) < 1e-9
            now.append(r)
            if d == 1:
                assert abs(r - 949.0) < 1e-9
    assert len(oracle) == 1600
    assert abs(np.mean(oracle) - 989.0) < 1e-9, np.mean(oracle)
    assert abs(np.mean(now) - 499.0) < 1e-9, np.mean(now)
    ok(f"AT15 items 1, 2, 4: oracle mean {np.mean(oracle):.3f}, declare-at-once mean "
       f"{np.mean(now):.3f}, one step off = 949 (all 1,600 start cells)")
    env.reset("train", 0)
    g = 0.0
    for t in range(50):
        obs, r, done = env.step(grid.LISTEN)
        g += r
        assert done == (t == 49)
        assert (obs is None) == (t == 49)
    assert g == -50.0
    ok("AT15 item 3: fifty listens end on the fiftieth with return -50 and no reading")


def check_at16_at17_at18():
    env = make_env(sigma=0.0)
    for k in range(50):
        obs = env.reset("train", k)
        h = env.hidden_state()
        hd, src = h["heading_idx"], h["source_idx"]
        assert obs == formula_itd_us(hd, src)
        out = env.step(grid.TURN_LEFT)
        assert len(out) == 3
        assert abs(out[0] - formula_itd_us((hd + 1) % N, src)) < 1e-9
        out = env.step(grid.LISTEN)
        assert abs(out[0] - formula_itd_us((hd + 1) % N, src)) < 1e-9
        out = env.step(grid.TURN_RIGHT)
        out = env.step(grid.TURN_RIGHT)
        assert abs(out[0] - formula_itd_us((hd - 1) % N, src)) < 1e-9
        assert isinstance(out[0], float) and isinstance(out[1], float) and out[2] is False
    ok("AT16 items 1-4: readings follow actions (item 5 needs a table, not built here)")

    seq = [0, 0, 2, 1, 2, 2, 0, 1, 1, 2]

    def play(sigma):
        e = make_env(sigma=sigma)
        r = [e.reset("train", 11)]
        for a in seq:
            r.append(e.step(a)[0])
        return np.array(r)
    r0, r20, r40 = play(0.0), play(20.0), play(40.0)
    assert np.allclose(r40 - r0, 2 * (r20 - r0), rtol=0, atol=1e-9)
    assert np.abs(r20 - r0).max() > 1.0
    env20 = make_env(sigma=20.0)
    diffs = np.empty(20000)
    for k in range(20000):
        obs = env20.reset("train", k)
        diffs[k] = obs - env20.hidden_state()["reading_us"]
    assert abs(diffs.mean()) < 1.0, diffs.mean()
    assert abs(diffs.std() - 20.0) < 1.0, diffs.std()
    ok(f"AT17 noise is added as specified (mean {diffs.mean():+.3f} us, sd {diffs.std():.3f} us "
       f"over 20,000 episodes)")

    e = make_env()
    raises(RuntimeError, e.step, 0)
    e.reset("train", 0)
    raises(ValueError, e.step, 4)
    raises(ValueError, e.step, -1)
    e.step(grid.DECLARE)
    raises(RuntimeError, e.step, 0)
    raises(ValueError, EnvConfig, sigma_us=-1.0)
    raises(ValueError, EnvConfig, step_limit=0)
    raises(ValueError, EnvConfig, declare_scale=0.0)
    raises(ValueError, EnvConfig, step_cost=-1.0)
    raises(ValueError, EnvConfig, train_start_rule="centered")
    ok("AT18 misuse fails loudly")


# ---------------------------------------------------------------- AT3
def starts_and_readings(agent_factory, seed, n_train=300, n_val=120, sigma=20.0):
    env = make_env(sigma=sigma, seed=seed)
    agent = agent_factory(seed)
    log = []
    for k in range(n_train):
        env.reset("train", k)
        h = env.hidden_state()
        log.append(("train", k, h["heading_idx"], h["source_idx"]))
        harness.run_training_episode(env, agent, k)
    for k in range(n_val):
        env.reset("val", k)
        h = env.hidden_state()
        log.append(("val", k, h["heading_idx"], h["source_idx"]))
        harness.run_logged_episode(env, agent, "val", k, greedy=True)
    return log


def check_at3():
    factories = {
        "no_memory": lambda seed: NoMemoryRule(),
        "check": lambda seed: CheckRule(),
        "random": lambda seed: RandomRule(agent_rng(seed)),
    }
    try:  # the throwaway learners, if that folder still exists
        from throwaway_algorithms.tabular_td import TabularTD

        def learner(rule, eps, sb):
            return lambda seed: TabularTD(states.make_state_builder(sb), rule, agent_rng(seed),
                                          alpha_start=0.1, alpha_end=0.1, eps_start=eps,
                                          eps_end=eps, decay_episodes=1, q_init=0.0)
        factories["q_S1_eps0.1"] = learner("q", 0.1, "S1")
        factories["q_S1_eps0.5"] = learner("q", 0.5, "S1")
        factories["sarsa_B_eps0.1"] = learner("sarsa", 0.1, "B")
    except ImportError:
        print("      (throwaway_algorithms not found: AT3 run with the hand-written rules only)")
    logs = {name: starts_and_readings(f, seed=7) for name, f in factories.items()}
    ref = logs["no_memory"]
    for name, log in logs.items():
        assert log == ref, f"{name} saw different episode starts"
    other = starts_and_readings(factories["no_memory"], seed=8)
    assert other[:300] != ref[:300], "changing the seed must change training starts"
    assert other[300:] == ref[300:], "validation starts depend on eval_seed only"

    def replay(seed_env):
        r = [seed_env.reset("train", 5)]
        for a in [0, 2, 2, 1, 1, 0, 2]:
            r.append(seed_env.step(a)[0])
        return r
    assert replay(make_env(sigma=20.0)) == replay(make_env(sigma=20.0))
    ok(f"AT3 same seed, same environment for {len(factories)} agents; new seed changes training "
       f"starts but not validation starts")


# ---------------------------------------------------------------- states, rules, interface
def check_states():
    b = states.bin_of
    assert [b(-261), b(-260), b(-40.01), b(-40), b(0), b(40), b(40.01), b(260), b(260.01)] == \
           [0, 1, 1, 2, 2, 2, 3, 3, 4]
    rng = np.random.default_rng(0)
    for name, cls in states.STATE_BUILDERS.items():
        sb = cls()
        seen = set()
        for _ in range(3000):
            s = sb.reset(float(rng.normal(0, 300)))
            assert 0 <= s < sb.n_states
            seen.add(s)
            for _ in range(int(rng.integers(1, 12))):
                s = sb.update(int(rng.integers(0, 3)), float(rng.normal(0, 300)))
                assert 0 <= s < sb.n_states
                seen.add(s)
                assert isinstance(sb.describe(s), str)
        print(f"      state {name}: table size {sb.n_states}, {len(seen)} states reached by random play")
    assert states.S0.n_states == 5 and states.S1.n_states == 10
    assert states.OptionA.n_states == 120 and states.OptionB.n_states == 360
    sb = states.S1()
    assert sb.reset(0.0) == 2 and sb.update(grid.LISTEN, 0.0) == 2
    assert sb.update(grid.TURN_LEFT, 0.0) == 7 and sb.update(grid.LISTEN, 300.0) == 9
    sb = states.OptionB()
    assert sb.reset(30.0) == 2
    assert sb.update(grid.LISTEN, 70.0) == 3 + 5          # mean 50 -> left, 1 listen
    assert sb.update(grid.LISTEN, -10.0) == 2 + 10        # mean 30 -> center, 2 listens
    s = sb.update(grid.TURN_RIGHT, -300.0)                # prev mean center, turned right
    assert s == 0 + 0 + 20 * 3 + 120 * 2
    ok("state builders: bin edges, sizes 5 / 10 / 120 / 360, indices in range")


def check_rules():
    env0 = make_env(sigma=0.0)
    m_now = harness.evaluate(env0, DeclareNowRule())
    m_lis = harness.evaluate(env0, ListenForeverRule())
    m_nm = harness.evaluate(env0, NoMemoryRule())
    m_ck = harness.evaluate(env0, CheckRule())
    orc = harness.oracle_returns(env0)
    assert abs(m_now["return"] - 499.0) < 1e-9
    assert m_lis["return"] == -50.0 and m_lis["timeout_rate"] == 1.0
    assert abs(orc - 989.0) < 1e-9
    assert abs(m_nm["completion"] - 0.975) < 1e-9 and m_nm["completion_behind"] == 0.0
    assert m_ck["completion"] == 1.0 and m_ck["completion_behind"] == 1.0
    assert abs(m_ck["return"] - (989.0 - 2 / 40)) < 1e-9   # the check costs 2 actions on the dead-ahead start
    ok(f"rules at sigma 0 on the balanced evaluation: oracle {orc:.2f}, declare now "
       f"{m_now['return']:.2f}, listen forever {m_lis['return']:.0f}, no memory "
       f"{m_nm['return']:.2f} ({m_nm['completion']:.1%}), check {m_ck['return']:.2f} "
       f"({m_ck['completion']:.1%})")


def check_speed():
    env = make_env(sigma=20.0)
    agent = CheckRule()
    t0 = time.perf_counter()
    steps = 0
    for k in range(5000):
        _, n = harness.run_training_episode(env, agent, k)
        steps += n
    dt = time.perf_counter() - t0
    print(f"      speed: {steps / dt:,.0f} environment steps/s, {5000 / dt:,.0f} episodes/s "
          f"(formula front end, check rule, one process)")


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}")
    check_at2_at7()
    check_at8_at9()
    check_at15()
    check_at16_at17_at18()
    check_at3()
    check_states()
    check_rules()
    check_speed()
    print(f"ALL {len(PASSED)} CHECKS PASSED")
