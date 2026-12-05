"""Throwaway learners scored on HO4 with no retraining on HO4. With check.py, the only file that
joins the scaffolding to throwaway_algorithms/. ~18 core-minutes, 5 workers.

    .venv/bin/python spikes/oq22_ho4/run_learning.py [--seeds 8] [--workers 5]

The ILD window spike's 50 ms main-run agents (B + ILD, Q-learning and SARSA, sigma_ITD 20 and
80, seeds 0-7, trained on T1-T4 mixed) saved their Q tables rounded to 3 decimals, so they are
retrained here exactly as there (same specs, settings and seeds: initial Q 1000, step size
0.01 -> 0.001, exploration 0.1 -> 0.01 over the first 200,000 of 400,000 episodes, validation
1,000 'val' episodes every 5,000), and their Q tables are saved at full precision
(.cache/oq22_ho4/learn/<name>.npz). Each agent is then scored greedily on the 40,000 balanced
'test' episodes (eval seed 20261116) in echo-free, T4 and HO4, each room alone, so room
differences are paired per episode. Reproduction check: the retrained agents' echo-free and
T4 scores against the ILD window spike's JSONs, and the Q tables against its rounded ones.
Writes .cache/oq22_ho4/learn/<name>.json (+ .npz).
"""
import argparse
import json
import math
import os
import time
from multiprocessing import get_context

from common_o import *  # noqa: F401,F403
from scaffold import harness
from scaffold.env import SoundEnv, TableFrontEnd
from scaffold.seeding import agent_rng
from scaffold.states import make_state_builder

EVAL_SEED = 20261116
HP = dict(alpha_start=0.01, alpha_end=0.001, eps_start=0.1, eps_end=0.01, q_init=1000.0, decay_episodes=200000)
OUT = CACHE / "learn"
OUT.mkdir(exist_ok=True)
EVAL_ROOMS = [ECHO_FREE, "T4", "HO4"]
KEEP = ("return_1000", "se_1000", "completion", "n_actions", "n_listens", "timeout", "completion_near_ahead",
        "completion_near_behind", "completion_behind", "turn_before_declare_when_first_centered")
_FE = {}


def frontend():
    if not _FE:
        _FE["fe"] = TableFrontEnd({n: (load_itd(n), load_ild(n, "w50")) for n in TRAIN_ROOMS + [ECHO_FREE, "HO4"]})
    return _FE["fe"]


def make_agent(algo, seed, edge):
    from throwaway_algorithms.tabular_td import TabularTD
    return TabularTD(make_state_builder("BI", edge), algo, agent_rng(seed), **HP)


def evaluate_rooms(agent, spec):
    sg = spec["sigma"]
    final, rets = {}, {}
    for r in EVAL_ROOMS:
        e = SoundEnv(frontend(), [r], sigma_itd_us=sg, sigma_ild_db=spec["ratio"] * sg, seed=spec["seed"],
                     eval_seed=EVAL_SEED)
        m = harness.evaluate(e, agent, "test", spec["final_episodes"], keep_episodes=True)
        rets[r] = m.pop("_rec")[:, 7]
        final[r] = {k: m[k] for k in KEEP}
    pairs = {}
    for a_, b_ in (("HO4", "T4"), (ECHO_FREE, "HO4"), (ECHO_FREE, "T4")):
        x = rets[a_] - rets[b_]
        pairs[f"{a_} - {b_}"] = [float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))]
    return final, pairs


def run(spec):
    path = OUT / (spec["name"] + ".json")
    if path.exists():
        return spec["name"], None
    t0, c0 = time.perf_counter(), time.process_time()
    agent = make_agent(spec["algo"], spec["seed"], spec["edge"])
    env = SoundEnv(frontend(), spec["train_rooms"], sigma_itd_us=spec["sigma"],
                   sigma_ild_db=spec["ratio"] * spec["sigma"], seed=spec["seed"], eval_seed=EVAL_SEED)
    tr = harness.train(env, agent, spec["episodes"], 5000, 1000)
    q = np.array(agent.Q, dtype=np.float64)
    np.savez(OUT / (spec["name"] + ".npz"), q=q)
    final, pairs = evaluate_rooms(agent, spec)
    # reproduction check against the ILD window spike's run of the same spec
    prev = json.load(open(WIN_CACHE / "learn" / (spec["name"] + ".json")))
    repro = dict(echo_free=final[ECHO_FREE]["return_1000"] - prev["final"][ECHO_FREE]["return_1000"],
                 T4=final["T4"]["return_1000"] - prev["final"]["T4"]["return_1000"],
                 q_max_abs_vs_rounded=float(np.abs(q - np.array(prev["q_table"])).max()),
                 curve_identical=[c["return_1000"] for c in tr["curve"]] == [c["return_1000"] for c in prev["curve"]])
    out = dict(spec=spec, final=final, paired=pairs, repro=repro, curve=tr["curve"],
               seconds_train=tr["seconds_train"], seconds_val=tr["seconds_eval"],
               seconds_total=time.perf_counter() - t0, core_s=time.process_time() - c0)
    tmp = str(path) + ".tmp"
    json.dump(out, open(tmp, "w"), separators=(",", ":"))
    os.replace(tmp, path)
    return spec["name"], (final["HO4"]["return_1000"], final["T4"]["return_1000"], repro, out["core_s"])


def specs(seeds):
    edge, ratio = SETTINGS["w50"]
    out = []
    for sd in range(seeds):
        for sg in (20, 80):
            for al in ("q", "sarsa"):
                out.append(dict(episodes=400000, final_episodes=40000, mode="main",
                                name=f"main_BI_w50_{al}_s{sg}_seed{sd}", state="BI", algo=al, sigma=sg, seed=sd,
                                window="w50", edge=edge, ratio=ratio, train_rooms=TRAIN_ROOMS, eval_rooms=EVAL_ROOMS))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    t0 = time.perf_counter()
    with get_context("spawn").Pool(a.workers) as pool:
        for i, (name, r) in enumerate(pool.imap_unordered(run, specs(a.seeds)), 1):
            msg = "skip" if r is None else (f"HO4 {r[0]:.1f} T4 {r[1]:.1f} repro EF {r[2]['echo_free']:+.4f} "
                                            f"T4 {r[2]['T4']:+.4f} q {r[2]['q_max_abs_vs_rounded']:.4f} {r[3]:.0f} core-s")
            print(f"{i}/32 {name} {msg} (elapsed {time.perf_counter()-t0:.0f}s)", flush=True)
