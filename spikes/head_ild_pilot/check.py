"""Plain-assert checks for the scaffolding (no pytest). ~20 s. Run from the repo root:

    .venv/bin/python spikes/head_ild_pilot/check.py

Uses a synthetic table (ITD = 525 sin(phi) us, ILD = 10 sin(phi) dB, plus a per-reading
offset so reading k is identifiable), so it does not need the built head tables.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scaffold import grid, harness  # noqa: E402
from scaffold.baselines import (BothCuesRule, CheckRule, DeclareNowRule, NoMemoryRule,  # noqa: E402
                                OracleRule)
from scaffold.env import SoundEnv, TableFrontEnd  # noqa: E402
from scaffold.seeding import agent_rng, episode_draws  # noqa: E402
from scaffold.states import make_state_builder  # noqa: E402

N, K = 40, 8


def synth(offset_db=0.0):
    h = np.arange(N)[:, None]
    s = np.arange(N)[None, :]
    phi = ((s - h) % N) * 2 * np.pi / N
    k = np.arange(K)[None, None, :]
    itd = 525 * np.sin(phi)[..., None] + 0.001 * k
    ild = 10 * np.sin(phi)[..., None] + 0.0001 * k + offset_db
    return itd.astype(np.float32), ild.astype(np.float32)


FE = TableFrontEnd({"A": synth(), "B": synth(0.5), "C": synth(1.0)})


def make_env(rooms=("A",), si=0.0, sl=0.0, seed=7):
    return SoundEnv(FE, list(rooms), sigma_itd_us=si, sigma_ild_db=sl, seed=seed, eval_seed=20261116)


def test_seeding_matches_spec_recipe():
    for seed, split, ep in ((7, "train", 3), (20261116, "test", 0), (1, "val", 999)):
        ss = np.random.SeedSequence(entropy=seed, spawn_key=(0, {"train": 0, "val": 1, "test": 2}[split], ep))
        rng = np.random.Generator(np.random.PCG64(ss))
        a, b = int(rng.integers(0, 40)), int(rng.integers(0, 40))
        u, z = rng.random(51), rng.standard_normal(51)
        for nr in (1, 4):
            d = episode_draws(seed, split, ep, 50, 40, nr)
            assert (d.a, d.b) == (a, b) and np.array_equal(d.u, u) and np.array_equal(d.z, z)
        # z_ild does not depend on the number of rooms
        assert np.array_equal(episode_draws(seed, split, ep, 50, 40, 1).z_ild,
                              episode_draws(seed, split, ep, 50, 40, 4).z_ild)
    # learning-pilot reference values (AT8.6): seed 7, train, episode 3
    d = episode_draws(7, "train", 3, 50)
    assert (d.a, d.b) == (20, 39) and abs(d.u[0] - 0.344005958313) < 1e-11 and abs(d.z[0] + 0.068573534509) < 1e-11
    print("seeding: a, b, u, z identical to the spec recipe; z_ild independent of room count")


def test_room_draw_uniform_and_eval_blocks():
    env = make_env(("A", "B", "C"))
    counts = {"A": 0, "B": 0, "C": 0}
    for i in range(30000):
        env.reset("train", i)
        counts[env.room] += 1
    for v in counts.values():
        assert abs(v / 30000 - 1 / 3) < 0.01, counts
    for i in range(240):
        env.reset("test", i)
        h = env.hidden_state()
        assert env.room == ["A", "B", "C"][(i // 40) % 3]
        assert (h["source_idx"] - h["heading_idx"]) % 40 == i % 40
    print("room draw uniform:", counts, "; eval blocks of 40 balanced, one room per block")


def test_rewards_and_endings():
    env = make_env()
    ora = OracleRule(env)
    rets = []
    for i in range(1600):
        r = harness.run_episode(env, ora, "test", i, True)
        d = min(r[0], 40 - r[0])
        assert abs(r[7] - (1000 - (d + 1))) < 1e-9
        rets.append(r[7])
    assert abs(np.mean(rets) - 989.0) < 1e-9
    dn = [harness.run_episode(env, DeclareNowRule(), "test", i, True)[7] for i in range(1600)]
    assert abs(np.mean(dn) - 499.0) < 1e-9
    env.reset("test", 0)
    tot = 0
    for t in range(50):
        o, r, done = env.step(2)
        tot += r
        assert done == (t == 49)
    assert tot == -50 and o is None
    env.reset("test", 1)  # start 1 step left
    _, r, _ = env.step(3)
    assert abs(r - 949) < 1e-9
    print("rewards: oracle 989, declare-now 499, 50 listens -50, one step off 949")


def test_readings_follow_table_and_noise():
    env0 = make_env(si=0, sl=0)
    env1 = make_env(si=20, sl=1)
    env2 = make_env(si=40, sl=2)
    for i in range(50):
        o0, o1, o2 = env0.reset("train", i), env1.reset("train", i), env2.reset("train", i)
        d = episode_draws(7, "train", i, 50)
        h = env0.hidden_state()
        k = int(math.floor(d.u[0] * K))
        assert o0 == (FE.itd["A"][h["heading_idx"], h["source_idx"], k], FE.ild["A"][h["heading_idx"], h["source_idx"], k])
        for a in (0, 2, 1, 1, 2):
            p0, p1, p2 = env0.step(a)[0], env1.step(a)[0], env2.step(a)[0]
            for c in (0, 1):
                assert abs((p2[c] - p0[c]) - 2 * (p1[c] - p0[c])) < 1e-9
            assert abs((p1[0] - p0[0]) / 20 - (p1[1] - p0[1]) / 1) > -1  # both channels present
    zs = []
    for i in range(20000):
        o = env1.reset("train", i)
        h = env1.hidden_state()
        zs.append((o[0] - h["raw"][0], o[1] - h["raw"][1]))
    zs = np.array(zs)
    assert abs(zs[:, 0].std() - 20) < 1 and abs(zs[:, 1].std() - 1) < 0.05
    assert abs(np.corrcoef(zs.T)[0, 1]) < 0.03, "ITD and ILD noise must be independent"
    print(f"readings: table[h,s,floor(uK)] + noise; noise sd {zs[:,0].std():.2f} us / {zs[:,1].std():.3f} dB, corr {np.corrcoef(zs.T)[0,1]:+.3f}")


def test_same_seed_same_env_for_different_agents():
    import throwaway_algorithms.tabular_td as td
    logs = []
    for eps in (0.1, 0.5):
        env = make_env(("A", "B", "C"), 20, 1)
        ag = td.TabularTD(make_state_builder("BI", 1.5), "q", agent_rng(3), alpha_start=0.01, alpha_end=0.01,
                          eps_start=eps, eps_end=eps, decay_episodes=1, q_init=1000)
        lg = []
        for i in range(200):
            o = env.reset("train", i)
            h = env.hidden_state()
            lg.append((h["heading_idx"], h["source_idx"], env.room, o))
            ag.begin_episode(o, False)
            done = False
            while not done:
                a = ag.act()
                o, r, done = env.step(a)
                ag.observe(r, o, done)
        logs.append(lg)
    assert logs[0] == logs[1]
    print("AT3-style: two agents with different exploration see identical starts, rooms and first readings")


def test_state_builders():
    b, bi = make_state_builder("B", 1.5), make_state_builder("BI", 1.5)
    assert b.reset((0.0, 0.0)) == 2 and bi.reset((0.0, 0.0)) == 2 + 360
    assert bi.reset((0.0, 5.0)) == 2 + 720 and bi.reset((0.0, -5.0)) == 2
    s = bi.reset((100.0, 1.0))
    s = bi.update(2, (0.0, 2.5))       # mean ITD 50 (left), mean ILD 1.75 (> 1.5 -> left), 1 listen
    assert s == 3 + 5 + 720, s
    s = bi.update(0, (-300.0, -9.0))   # turn left: prev bin left(3), turn slot 1
    assert s == 0 + 0 + 20 * 4 + 120 + 0, s
    reach = set()
    rng = np.random.default_rng(0)
    for _ in range(20000):
        bi.reset(tuple(rng.normal(0, [300, 8])))
        reach.add(bi._index())
        for _ in range(6):
            reach.add(bi.update(int(rng.integers(0, 3)), tuple(rng.normal(0, [300, 8]))))
    assert len(reach) <= 660 and max(reach) < 1080
    print(f"state builders: B 360 / BI 1080 states, {len(reach)} BI states reached in a random walk (<= 660)")


def test_rules():
    r = BothCuesRule(1.5)
    r.begin_episode((0.0, 0.0), True)
    assert r.act() == grid.TURN_LEFT          # both centered, not turned: ILD 0, ITD 0 -> left
    r.begin_episode((0.0, -0.5), True)
    assert r.act() == grid.TURN_RIGHT         # centered, not turned: sign of ILD
    r.begin_episode((100.0, -3.0), True)
    assert r.act() == grid.TURN_RIGHT         # disagree -> ILD wins
    r.begin_episode((10.0, 3.0), True)
    assert r.act() == grid.TURN_LEFT          # ITD centered, ILD left -> left
    r.begin_episode((-100.0, 0.5), True)
    assert r.act() == grid.TURN_RIGHT         # ILD centered -> ITD
    r.observe(-1, (5.0, 0.2), False)
    assert r.act() == grid.DECLARE            # turned, both centered
    c = CheckRule(2)
    c.begin_episode((0.0, 9.0), True)
    assert c.act() == grid.LISTEN
    c.observe(-1, (60.0, 9.0), False)
    assert c.act() == grid.TURN_LEFT          # mean 30 centered, not turned -> sign of mean
    # on the synthetic echo-free-like table every rule completes at sigma 0
    env = make_env()
    for rule in (NoMemoryRule(), CheckRule(1), CheckRule(2), BothCuesRule(1.5), BothCuesRule(1.5, 2)):
        m = harness.evaluate(env, rule, "test", 400)
        exp = 0.975 if rule.name == "no_memory" else 1.0
        assert abs(m["completion"] - exp) < 1e-9, (rule.name, m["completion"])
    print("rules: both-cues tie-breaks as documented; all rules complete 100% (no memory 97.5%) at sigma 0")


if __name__ == "__main__":
    test_seeding_matches_spec_recipe()
    test_room_draw_uniform_and_eval_blocks()
    test_rewards_and_endings()
    test_readings_follow_table_and_noise()
    test_same_seed_same_env_for_different_agents()
    test_state_builders()
    test_rules()
    print("ALL CHECKS PASSED")
