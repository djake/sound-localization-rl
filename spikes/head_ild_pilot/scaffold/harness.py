"""Training loop and greedy evaluation. Knows agents only through agent_api.Agent.
No learning rule here. Adapted from spikes/learning_pilot/scaffold/harness.py.
"""
import math
import time

import numpy as np

from .grid import TURN_LEFT, TURN_RIGHT, LISTEN, DECLARE
from .states import CENTER_EDGE_US


def run_episode(env, agent, split, i, greedy):
    """Returns (start_dir, room, n_actions, n_listens, n_turns_before_declare, err, first_centered, ret)."""
    obs = env.reset(split, i)
    h0 = env.hidden_state()
    start = (h0["source_idx"] - h0["heading_idx"]) % env.n
    fc = abs(obs[0]) <= CENTER_EDGE_US
    agent.begin_episode(obs, greedy)
    ret, n, nl, nt, done = 0.0, 0, 0, 0, False
    a = None
    while not done:
        a = agent.act()
        obs, r, done = env.step(a)
        agent.observe(r, obs, done)
        ret += r
        n += 1
        if a == LISTEN:
            nl += 1
        elif a == TURN_LEFT or a == TURN_RIGHT:
            nt += 1
    if a == DECLARE:
        h = env.hidden_state()
        err = abs(((h["source_idx"] - h["heading_idx"] + env.n // 2) % env.n) - env.n // 2)
    else:
        err = -1
    return start, env.rooms.index(env.room), n, nl, nt, err, fc, ret


def evaluate(env, agent, split, n_episodes, keep_episodes=False):
    """Greedy, balanced (episode i starts i mod 40 steps to the left)."""
    rec = np.zeros((n_episodes, 8), dtype=np.float64)
    for i in range(n_episodes):
        rec[i] = run_episode(env, agent, split, i, True)
    return summarize(rec, env.n, keep_episodes)


def returns_for_scale(rec, scale, n=40):
    err, nact = rec[:, 5], rec[:, 2]
    dec = err >= 0
    out = -nact.copy()
    out[dec] += scale * (1 - err[dec] * 2 * math.pi / n / math.pi)
    return out


def summarize(rec, n=40, keep_episodes=False):
    start, room, nact, nlis, nturn, err, fc, ret = rec.T
    comp = (err >= 0) & (err <= 1)
    timeout = err < 0
    ret100 = returns_for_scale(rec, 100.0, n)
    assert np.allclose(returns_for_scale(rec, 1000.0, n), ret), "reward bookkeeping"
    fcm = fc.astype(bool)
    near_ahead = (start <= 2) | (start >= n - 2)            # within 18 deg of ahead
    near_behind = np.abs(start - n // 2) <= 2               # within 18 deg of behind
    se = lambda x: float(x.std(ddof=1) / math.sqrt(len(x)))  # noqa: E731
    out = dict(
        n=len(rec), return_1000=float(ret.mean()), se_1000=se(ret),
        return_100=float(ret100.mean()), se_100=se(ret100),
        completion=float(comp.mean()), n_actions=float(nact.mean()), n_listens=float(nlis.mean()),
        timeout=float(timeout.mean()),
        completion_near_ahead=float(comp[near_ahead].mean()),
        completion_near_behind=float(comp[near_behind].mean()),
        completion_ahead=float(comp[start == 0].mean()), completion_behind=float(comp[start == n // 2].mean()),
        listens_near_behind=float(nlis[near_behind].mean()),
        first_centered_share=float(fcm.mean()),
        turn_before_declare_when_first_centered=float(((nturn > 0) & (err >= 0))[fcm].mean()) if fcm.any() else None,
        completion_by_dir=[round(float(comp[start == d].mean()), 4) for d in range(n)],
        listens_by_dir=[round(float(nlis[start == d].mean()), 3) for d in range(n)],
        return_by_room=[float(ret[room == r].mean()) for r in range(int(room.max()) + 1)],
    )
    if keep_episodes:
        out["_rec"] = rec
    return out


def train(env, agent, n_train, eval_every, eval_episodes, progress=None):
    """Greedy validation ('val' split, balanced, rooms by block) every eval_every episodes."""
    curve = []
    t_train = t_eval = 0.0
    for ep0 in range(0, n_train + 1, eval_every):
        t0 = time.perf_counter()
        m = evaluate(env, agent, "val", eval_episodes)
        m = {k: m[k] for k in ("return_1000", "completion", "n_listens", "timeout",
                               "completion_near_behind", "turn_before_declare_when_first_centered")}
        m["train_episodes"] = ep0
        curve.append(m)
        t_eval += time.perf_counter() - t0
        if progress:
            progress(ep0, m)
        if ep0 >= n_train:
            break
        t0 = time.perf_counter()
        for i in range(ep0, min(ep0 + eval_every, n_train)):
            obs = env.reset("train", i)
            agent.begin_episode(obs, False)
            done = False
            while not done:
                a = agent.act()
                obs, r, done = env.step(a)
                agent.observe(r, obs, done)
        t_train += time.perf_counter() - t0
    return dict(curve=curve, seconds_train=t_train, seconds_eval=t_eval)
