"""Stage 3: hand-written rules per room and per ILD window, balanced evaluation.

    .venv/bin/python spikes/ild_window/run_rules.py [--episodes 40000] [--workers 5]

Rooms: each of the 7 rooms and echo-free, alone. Windows: w5 (pilot), w20, w50, w100.
sigma_ITD in {20, 80}; sigma_ILD = ratio(window) * sigma_ITD and the ILD centre edge =
edge(window), both the proposed values from results/windows_summary.json (w5: the pilot's
2.0 dB and 0.04 dB/us). Reward 1000, 'test' split, eval seed 20261116 (the pilot's), 40,000
episodes = 1,000 per starting direction. Every rule and room sees the same episodes.
ITD-only rules (check, check + k, no memory) do not depend on the window; they are run once
(in the w5 tasks). Writes results/rules_summary.json.
"""
import argparse
import json
import math
import time
from multiprocessing import get_context

from common_w import EVAL_ROOMS, RESULTS, WIN_KEYS
from frontends import frontend, window_settings
from scaffold import harness
from scaffold.baselines import (BothCuesRule, BothCuesTiebreakRule, CheckRule, DeclareNowRule, NoMemoryRule,
                                OracleRule, RandomRule)
from scaffold.env import SoundEnv
from scaffold.seeding import agent_rng

EVAL_SEED = 20261116
SIGMAS = [20, 80]
KEEP = ("return_1000", "se_1000", "completion", "n_actions", "n_listens", "timeout", "completion_near_ahead",
        "completion_near_behind", "completion_behind", "completion_by_dir")


def task(args):
    w, room, sigma, n_ep, edge, ratio = args
    env = SoundEnv(frontend(w), [room], sigma_itd_us=sigma, sigma_ild_db=ratio * sigma, seed=0, eval_seed=EVAL_SEED)
    rules = [BothCuesRule(edge, 1), BothCuesRule(edge, 2), BothCuesRule(edge, 4),
             BothCuesTiebreakRule(edge, 1), BothCuesTiebreakRule(edge, 2)]
    if w == "w5":
        rules = [RandomRule(agent_rng(7)), DeclareNowRule(), OracleRule(env), NoMemoryRule(),
                 CheckRule(1), CheckRule(2), CheckRule(4)] + rules
    out, recs = {}, {}
    t0 = time.perf_counter()
    for r in rules:
        m = harness.evaluate(env, r, "test", n_ep, keep_episodes=True)
        recs[r.name] = m.pop("_rec")
        out[r.name] = {k: m[k] for k in KEEP}
    return w, room, sigma, out, {k: v[:, 7] for k, v in recs.items()}, time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    ws = window_settings()
    # group by window so each worker keeps one front end loaded
    jobs = [(w, r, sg, a.episodes, *ws[w]) for w in WIN_KEYS for r in EVAL_ROOMS for sg in SIGMAS]
    res = {"settings": {w: {"edge_db": ws[w][0], "ratio_db_per_us": ws[w][1]} for w in WIN_KEYS},
           "episodes": a.episodes, "eval_seed": EVAL_SEED, "cells": {}, "seconds": {}, "paired": {}}
    rets = {}
    t0 = time.perf_counter()
    with get_context("spawn").Pool(a.workers, maxtasksperchild=16) as pool:
        for w, r, sg, out, rr, secs in pool.imap_unordered(task, jobs, chunksize=4):
            res["cells"][f"{w}|{r}|{sg}"] = out
            res["seconds"][f"{w}|{r}|{sg}"] = secs
            rets[(w, r, sg)] = rr
            print(f"{w} {r} s{sg}: both {out['both_cues']['return_1000']:.1f} ({secs:.0f}s, {time.perf_counter()-t0:.0f}s)",
                  flush=True)
    # paired differences: both-cues rules minus check rules, and each room minus echo-free (same episodes)
    for (w, r, sg), rr in rets.items():
        base = rets[("w5", r, sg)]
        ef = rets[(w, "echo_free", sg)]
        d = {}
        for a_, b_ in (("both_cues", "check"), ("both_cues_k2", "check_k2"), ("both_cues", "check_k2")):
            x = rr[a_] - base[b_]
            d[f"{a_} - {b_}"] = [float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))]
        for name in rr:
            x = rr[name] - ef[name]
            d[f"{name}: room - echo_free"] = [float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))]
        res["paired"][f"{w}|{r}|{sg}"] = d
    res["total_core_seconds"] = float(sum(res["seconds"].values()))
    json.dump(res, open(RESULTS / "rules_summary.json", "w"))
    print("done", res["total_core_seconds"] / 60, "core-min")
