"""Part 6: throwaway Q-learning and SARSA on the mixed training rooms. The only file (with
check.py) that joins the scaffolding to throwaway_algorithms/.

    .venv/bin/python spikes/head_ild_pilot/run_learning.py [--episodes 400000] [--seeds 8] [--workers 5]

Grid: {q, sarsa} x {B, BI} x sigma_ITD {20, 80} (sigma_ILD = ratio * sigma_ITD) x seeds.
Settings from the learning pilot: initial Q 1000; step size 0.01 -> 0.001 and exploration
0.1 -> 0.01, linear over the first 200,000 episodes. Validation: 1,000 greedy 'val' episodes
on the training rooms every 5,000 episodes. Final: 40,000 greedy 'test' episodes on the
training rooms and on each held-out room (the same episodes as run_rules.py).
Each run writes .cache/head_ild_pilot/learn/<name>.json; finished runs are skipped.
"""
import argparse
import json
import os
import time
from multiprocessing import get_context

from common import CACHE, RESULTS, TRAIN_ROOMS, HELDOUT_ROOMS, load_table, ALL_TABLES, ECHO_FREE
from scaffold import harness
from scaffold.env import SoundEnv, TableFrontEnd
from scaffold.seeding import agent_rng
from scaffold.states import make_state_builder

EVAL_SEED = 20261116
HP = dict(alpha_start=0.01, alpha_end=0.001, eps_start=0.1, eps_end=0.01, q_init=1000.0, decay_episodes=200000)
OUT = CACHE / "learn"
OUT.mkdir(exist_ok=True)
_FE = None


def _init():
    global _FE
    _FE = TableFrontEnd({n: load_table(n)[:2] for n in ALL_TABLES if n != ECHO_FREE})


def make_agent(algo, state, seed, edge):
    from throwaway_algorithms.tabular_td import TabularTD
    return TabularTD(make_state_builder(state, edge), algo, agent_rng(seed), **HP)


def run(spec):
    path = OUT / (spec["name"] + ".json")
    if path.exists():
        return spec["name"], None
    t0 = time.perf_counter()
    sg, ratio, edge = spec["sigma"], spec["ratio"], spec["edge"]
    env = SoundEnv(_FE, TRAIN_ROOMS, sigma_itd_us=sg, sigma_ild_db=ratio * sg, seed=spec["seed"],
                   eval_seed=EVAL_SEED)
    agent = make_agent(spec["algo"], spec["state"], spec["seed"], edge)
    tr = harness.train(env, agent, spec["episodes"], 5000, 1000)
    final = {}
    t1 = time.perf_counter()
    for set_name, rooms in [("train", TRAIN_ROOMS)] + [(h, [h]) for h in HELDOUT_ROOMS]:
        e = SoundEnv(_FE, rooms, sigma_itd_us=sg, sigma_ild_db=ratio * sg, seed=spec["seed"], eval_seed=EVAL_SEED)
        final[set_name] = harness.evaluate(e, agent, "test", spec["final_episodes"])
    q = agent.Q
    # greedy first action in "first reading centered" states (B index 2; BI 2 + 360 * ild bin)
    first = {"B_center": q[2].index(max(q[2]))} if spec["state"] == "B" else {
        f"BI_center_ild{b}": q[2 + 360 * b].index(max(q[2 + 360 * b])) for b in range(3)}
    out = dict(spec=spec, curve=tr["curve"], final=final, first_centered_greedy_action=first,
               seconds_train=tr["seconds_train"], seconds_val=tr["seconds_eval"],
               seconds_final=time.perf_counter() - t1, seconds_total=time.perf_counter() - t0,
               q_table=[[round(v, 2) for v in row] for row in q])
    tmp = str(path) + ".tmp"
    json.dump(out, open(tmp, "w"), separators=(",", ":"))
    os.replace(tmp, path)
    return spec["name"], (final["train"]["return_1000"], out["seconds_total"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=400000)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--final-episodes", type=int, default=40000)
    ap.add_argument("--only", default=None, help="comma list of state names")
    a = ap.parse_args()
    s = json.load(open(RESULTS / "tables_summary.json"))
    edge, ratio = s["ild_edge_used_db"], s["noise_scale"]["ratio_used_db_per_us"]
    states = a.only.split(",") if a.only else ["BI", "B"]
    specs = [dict(name=f"{st}_{al}_s{sg}_seed{sd}_n{a.episodes}", state=st, algo=al, sigma=sg, seed=sd,
                  episodes=a.episodes, final_episodes=a.final_episodes, edge=edge, ratio=ratio)
             for sd in range(a.seeds) for sg in (20, 80) for st in states for al in ("q", "sarsa")]
    t0 = time.perf_counter()
    with get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        for i, (name, r) in enumerate(pool.imap_unordered(run, specs), 1):
            msg = "skip" if r is None else f"final train return {r[0]:.1f} in {r[1]:.0f}s"
            print(f"{i}/{len(specs)} {name} {msg} (elapsed {time.perf_counter()-t0:.0f}s)", flush=True)
