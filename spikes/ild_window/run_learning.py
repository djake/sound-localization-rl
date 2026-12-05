"""Stage 4: throwaway Q-learning and SARSA per ILD window, evaluated per room. With check.py,
the only file that joins the scaffolding to throwaway_algorithms/.

    .venv/bin/python spikes/ild_window/run_learning.py main   [--seeds 8] [--workers 5]
    .venv/bin/python spikes/ild_window/run_learning.py reeval [--seeds 8] [--workers 5]
    .venv/bin/python spikes/ild_window/run_learning.py check --window w50 [--seeds 8] [--workers 5]

main   : state BI (Option B + ILD bin), {q, sarsa} x windows {w20, w50, w100} x sigma_ITD {20, 80}
         x seeds. Trained on T1-T4 mixed (room drawn per episode, as in the pilot).
reeval : the pilot's saved Q tables (seeds 0..n-1), plain B and BI at the 5 ms window,
         re-evaluated per room. B uses ITD only, so it is window-independent and is the
         plain-B reference for every window.
check  : BI trained only on echo_free or only on T4, at one window; evaluated on both.
Every agent is evaluated greedily on 40,000 balanced 'test' episodes (eval seed 20261116, the
same episodes as run_rules.py) in each of the 7 rooms and echo-free (check: echo_free, T4).
sigma_ILD = ratio(window) * sigma_ITD and the ILD centre edge = edge(window), the proposed
values in results/windows_summary.json (w5: 2.0 dB, 0.04 dB/us, as in the pilot).
Settings from the pilot: initial Q 1000; step size 0.01 -> 0.001, exploration 0.1 -> 0.01,
linear over the first 200,000 of 400,000 episodes; validation 1,000 greedy 'val' episodes on
the training room(s) every 5,000.
Each run writes .cache/ild_window/learn/<name>.json; finished runs are skipped.
"""
import argparse
import json
import math
import os
import time
from multiprocessing import get_context

import numpy as np

from common_w import CACHE, EVAL_ROOMS, PILOT_CACHE, TRAIN_ROOMS
from frontends import frontend, window_settings
from scaffold import harness
from scaffold.env import SoundEnv
from scaffold.seeding import agent_rng
from scaffold.states import make_state_builder

EVAL_SEED = 20261116
HP = dict(alpha_start=0.01, alpha_end=0.001, eps_start=0.1, eps_end=0.01, q_init=1000.0, decay_episodes=200000)
OUT = CACHE / "learn"
OUT.mkdir(exist_ok=True)
KEEP = ("return_1000", "se_1000", "completion", "n_actions", "n_listens", "timeout", "completion_near_ahead",
        "completion_near_behind", "completion_behind", "turn_before_declare_when_first_centered",
        "completion_by_dir", "listens_by_dir")


def make_agent(algo, state, seed, edge):
    from throwaway_algorithms.tabular_td import TabularTD
    return TabularTD(make_state_builder(state, edge), algo, agent_rng(seed), **HP)


def evaluate_rooms(agent, spec, rooms):
    fe = frontend(spec["window"])
    sg = spec["sigma"]
    final, rets = {}, {}
    for r in rooms:
        e = SoundEnv(fe, [r], sigma_itd_us=sg, sigma_ild_db=spec["ratio"] * sg, seed=spec["seed"], eval_seed=EVAL_SEED)
        m = harness.evaluate(e, agent, "test", spec["final_episodes"], keep_episodes=True)
        rets[r] = m.pop("_rec")[:, 7]
        final[r] = {k: m[k] for k in KEEP}
    ref = "echo_free" if "echo_free" in rooms else None
    if ref:
        for r in rooms:
            x = rets[r] - rets[ref]          # same episodes in every room: paired
            final[r]["minus_echo_free"] = [float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))]
    return final


def run(spec):
    path = OUT / (spec["name"] + ".json")
    if path.exists():
        return spec["name"], None
    t0 = time.perf_counter()
    agent = make_agent(spec["algo"], spec["state"], spec["seed"], spec["edge"])
    tr = None
    if spec["mode"] == "reeval":
        src = json.load(open(PILOT_CACHE / "learn" / spec["pilot_file"]))
        agent.Q = [list(map(float, row)) for row in src["q_table"]]
        pilot_train = src["final"]["train"]["return_1000"]
    else:
        env = SoundEnv(frontend(spec["window"]), spec["train_rooms"], sigma_itd_us=spec["sigma"],
                       sigma_ild_db=spec["ratio"] * spec["sigma"], seed=spec["seed"], eval_seed=EVAL_SEED)
        tr = harness.train(env, agent, spec["episodes"], 5000, 1000)
    t1 = time.perf_counter()
    final = evaluate_rooms(agent, spec, spec["eval_rooms"])
    out = dict(spec=spec, final=final, seconds_total=time.perf_counter() - t0, seconds_final=time.perf_counter() - t1)
    if tr:
        out.update(curve=tr["curve"], seconds_train=tr["seconds_train"], seconds_val=tr["seconds_eval"],
                   q_table=[[round(v, 3) for v in row] for row in agent.Q])
    else:
        # sanity: re-evaluated training-room mean vs the pilot's own 'train' figure (rounded Q)
        out["pilot_train_return"] = pilot_train
        out["reeval_train_mean"] = float(np.mean([final[r]["return_1000"] for r in TRAIN_ROOMS]))
    tmp = str(path) + ".tmp"
    json.dump(out, open(tmp, "w"), separators=(",", ":"))
    os.replace(tmp, path)
    return spec["name"], (np.mean([final[r]["return_1000"] for r in spec["eval_rooms"]]), out["seconds_total"])


def specs_for(mode, seeds, window=None):
    ws = window_settings()
    base = dict(episodes=400000, final_episodes=40000, mode=mode)
    out = []
    if mode == "main":
        for w in ("w20", "w50", "w100"):
            for sd in range(seeds):
                for sg in (20, 80):
                    for al in ("q", "sarsa"):
                        out.append(dict(base, name=f"main_BI_{w}_{al}_s{sg}_seed{sd}", state="BI", algo=al, sigma=sg,
                                        seed=sd, window=w, edge=ws[w][0], ratio=ws[w][1], train_rooms=TRAIN_ROOMS,
                                        eval_rooms=EVAL_ROOMS))
    elif mode == "reeval":
        for st in ("B", "BI"):
            for sd in range(seeds):
                for sg in (20, 80):
                    for al in ("q", "sarsa"):
                        out.append(dict(base, name=f"reeval_{st}_w5_{al}_s{sg}_seed{sd}", state=st, algo=al, sigma=sg,
                                        seed=sd, window="w5", edge=2.0, ratio=0.04, train_rooms=TRAIN_ROOMS,
                                        eval_rooms=EVAL_ROOMS, pilot_file=f"{st}_{al}_s{sg}_seed{sd}_n400000.json"))
    elif mode == "check":
        for tr_room in ("echo_free", "T4"):
            for sd in range(seeds):
                for sg in (20, 80):
                    for al in ("q", "sarsa"):
                        out.append(dict(base, name=f"check_BI_{window}_train-{tr_room}_{al}_s{sg}_seed{sd}", state="BI",
                                        algo=al, sigma=sg, seed=sd, window=window, edge=ws[window][0],
                                        ratio=ws[window][1], train_rooms=[tr_room], eval_rooms=["echo_free", "T4"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["main", "reeval", "check"])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--window", default="w50")
    a = ap.parse_args()
    specs = specs_for(a.mode, a.seeds, a.window)
    t0 = time.perf_counter()
    with get_context("spawn").Pool(a.workers) as pool:
        for i, (name, r) in enumerate(pool.imap_unordered(run, specs), 1):
            msg = "skip" if r is None else f"mean return over eval rooms {r[0]:.1f} in {r[1]:.0f}s"
            print(f"{i}/{len(specs)} {name} {msg} (elapsed {time.perf_counter()-t0:.0f}s)", flush=True)
