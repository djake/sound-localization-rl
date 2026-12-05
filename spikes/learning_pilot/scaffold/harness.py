"""Training loop, greedy evaluation and logging. Knows agents only through
scaffold.agent_api.Agent. Contains no learning rule.
"""
import time

import numpy as np

from . import grid
from .states import bin_of, CENTER_BIN

EVAL_EPISODES = 1000   # 25 from each of the 40 starting directions (spec 4.8)


def run_training_episode(env, agent, episode_idx):
    """One training episode. Returns (episode_return, n_actions)."""
    obs = env.reset("train", episode_idx)
    agent.begin_episode(obs, False)
    total = 0.0
    n = 0
    done = False
    while not done:
        action = agent.act()
        obs, reward, done = env.step(action)
        agent.observe(reward, obs, done)
        total += reward
        n += 1
    return total, n


def run_logged_episode(env, agent, split, episode_idx, greedy=True):
    """One episode with everything the evaluation needs recorded.
    The hidden state is read by the harness only and never reaches the agent."""
    obs = env.reset(split, episode_idx)
    h0 = env.hidden_state()
    start_dir = grid.relative_idx(h0["source_idx"], h0["heading_idx"], n=env.n)
    first_centered = bin_of(obs) == CENTER_BIN
    agent.begin_episode(obs, greedy)
    total = 0.0
    actions = []
    done = False
    while not done:
        action = agent.act()
        obs, reward, done = env.step(action)
        agent.observe(reward, obs, done)
        total += reward
        actions.append(action)
    h = env.hidden_state()
    declared = actions[-1] == grid.DECLARE
    err = grid.error_steps(h["source_idx"], h["heading_idx"], n=env.n) if declared else -1
    n_turns = sum(1 for a in actions if a == grid.TURN_LEFT or a == grid.TURN_RIGHT)
    return {
        "episode_idx": episode_idx,
        "start_dir": start_dir,
        "first_centered": first_centered,
        "return": total,
        "n_actions": len(actions),
        "n_listens": sum(1 for a in actions if a == grid.LISTEN),
        "n_turns": n_turns,
        "declared": declared,
        "error_steps": err,
        "actions": actions,
    }


def evaluate(env, agent, split="val", n_episodes=EVAL_EPISODES, by_direction=False):
    """Greedy evaluation on the fixed, balanced episode set: episodes 0 .. n-1 of
    `split` under the environment's eval_seed. Returns a dict of metrics.

    completion = declared within one grid step (9 degrees) of the source.
    check_rate = among episodes whose first reading fell in the center bin, the
                 share where the agent turned at least once and then declared.
    """
    n = env.n
    ret = np.zeros(n_episodes)
    n_act = np.zeros(n_episodes)
    n_lis = np.zeros(n_episodes)
    n_turn = np.zeros(n_episodes)
    complete = np.zeros(n_episodes, dtype=bool)
    timeout = np.zeros(n_episodes, dtype=bool)
    start_dir = np.zeros(n_episodes, dtype=int)
    first_centered = np.zeros(n_episodes, dtype=bool)
    for i in range(n_episodes):
        r = run_logged_episode(env, agent, split, i, greedy=True)
        ret[i] = r["return"]
        n_act[i] = r["n_actions"]
        n_lis[i] = r["n_listens"]
        n_turn[i] = r["n_turns"]
        complete[i] = r["declared"] and r["error_steps"] <= 1
        timeout[i] = not r["declared"]
        start_dir[i] = r["start_dir"]
        first_centered[i] = r["first_centered"]
    ahead = start_dir == 0
    behind = start_dir == n // 2
    fc = first_centered
    out = {
        "return": float(ret.mean()),
        "completion": float(complete.mean()),
        "n_actions": float(n_act.mean()),
        "n_listens": float(n_lis.mean()),
        "n_turns": float(n_turn.mean()),
        "timeout_rate": float(timeout.mean()),
        "completion_ahead": float(complete[ahead].mean()),
        "completion_behind": float(complete[behind].mean()),
        "return_ahead": float(ret[ahead].mean()),
        "return_behind": float(ret[behind].mean()),
        "listens_ahead": float(n_lis[ahead].mean()),
        "listens_behind": float(n_lis[behind].mean()),
        "n_first_centered": int(fc.sum()),
        "check_rate": float(((n_turn > 0) & ~timeout)[fc].mean()) if fc.any() else float("nan"),
    }
    if by_direction:
        out["by_direction"] = {
            "completion": [float(complete[start_dir == d].mean()) for d in range(n)],
            "return": [float(ret[start_dir == d].mean()) for d in range(n)],
            "n_listens": [float(n_lis[start_dir == d].mean()) for d in range(n)],
            "n_actions": [float(n_act[start_dir == d].mean()) for d in range(n)],
        }
    return out


def oracle_returns(env, split="val", n_episodes=EVAL_EPISODES):
    """The oracle knows the source: it turns the short way and declares.
    Played through the real environment so the number is measured, not assumed."""
    total = np.zeros(n_episodes)
    for i in range(n_episodes):
        env.reset(split, i)
        h = env.hidden_state()
        s = grid.signed_steps(h["source_idx"], h["heading_idx"], n=env.n)
        action = grid.TURN_LEFT if s > 0 else grid.TURN_RIGHT
        g = 0.0
        for _ in range(abs(s)):
            _, r, _ = env.step(action)
            g += r
        _, r, done = env.step(grid.DECLARE)
        assert done
        total[i] = g + r
    return float(total.mean())


def eval_schedule(n_train_episodes, dense_every=1000, dense_until=20000, sparse_every=5000):
    """Evaluation points: every `dense_every` episodes up to `dense_until`, then
    every `sparse_every`, always including 0 and the end."""
    pts = set(range(0, min(dense_until, n_train_episodes) + 1, dense_every))
    pts |= set(range(0, n_train_episodes + 1, sparse_every))
    pts.add(n_train_episodes)
    return sorted(pts)


def train(env, agent, n_train_episodes, eval_points=None, eval_episodes=EVAL_EPISODES,
          train_block=1000, progress=None):
    """Train `agent` for `n_train_episodes` on the "train" split, with a greedy
    evaluation at every point in `eval_points` (numbers of completed training
    episodes). Pass eval_points=[] for no evaluation.

    Returns a dict with the learning curve, a block-averaged training summary and
    the time spent in training and in evaluation.
    """
    if eval_points is None:
        eval_points = eval_schedule(n_train_episodes)
    eval_points = sorted(eval_points)
    curve = []
    train_ret = np.zeros(n_train_episodes, dtype=np.float32)
    train_len = np.zeros(n_train_episodes, dtype=np.int16)
    t_train = 0.0
    t_eval = 0.0
    next_i = 0
    ep = 0
    while True:
        if next_i < len(eval_points) and eval_points[next_i] == ep:
            t0 = time.perf_counter()
            last = (ep == n_train_episodes)
            m = evaluate(env, agent, "val", eval_episodes, by_direction=last)
            m["train_episodes"] = ep
            curve.append(m)
            t_eval += time.perf_counter() - t0
            next_i += 1
            if progress is not None:
                progress(ep, m)
        if ep >= n_train_episodes:
            break
        stop = n_train_episodes
        if next_i < len(eval_points):
            stop = min(stop, eval_points[next_i])
        t0 = time.perf_counter()
        for k in range(ep, stop):
            g, n = run_training_episode(env, agent, k)
            train_ret[k] = g
            train_len[k] = n
        t_train += time.perf_counter() - t0
        ep = stop
    nb = n_train_episodes // train_block
    summary = {
        "block": train_block,
        "return": train_ret[:nb * train_block].reshape(nb, train_block).mean(axis=1).round(2).tolist(),
        "n_actions": train_len[:nb * train_block].reshape(nb, train_block).mean(axis=1).round(3).tolist(),
    }
    return {
        "curve": curve,
        "train_summary": summary,
        "seconds_train": t_train,
        "seconds_eval": t_eval,
        "n_train_episodes": n_train_episodes,
        "n_train_actions": int(train_len.sum()),
    }
