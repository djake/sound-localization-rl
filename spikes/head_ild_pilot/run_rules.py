"""Part 5: hand-written rules on the head tables, balanced evaluation.

    .venv/bin/python spikes/head_ild_pilot/run_rules.py [--episodes 40000] [--workers 5]

Room sets: 'train' (the 4 training rooms, one per block of 40 episodes, in turn) and each
held-out room alone. Noise dial: sigma_ITD in {0, 10, 20, 40, 80, 160} us and
sigma_ILD = ratio * sigma_ITD (ratio from results/tables_summary.json). 'test' split, eval
seed 20261116, 1,000 episodes per starting direction. Every rule sees the same episodes,
so differences between rules are paired; their SEs are computed on per-episode differences.
Writes results/rules_summary.json.
"""
import argparse
import json
import math
import time
from multiprocessing import get_context

import numpy as np

from common import RESULTS, TRAIN_ROOMS, HELDOUT_ROOMS, load_table, ALL_TABLES, ECHO_FREE
from scaffold import harness
from scaffold.baselines import (BothCuesRule, BothCuesTiebreakRule, CheckRule, DeclareNowRule, NoMemoryRule, OracleRule,
                                RandomRule)
from scaffold.env import SoundEnv, TableFrontEnd
from scaffold.seeding import agent_rng

EVAL_SEED = 20261116
SIGMAS = [0, 10, 20, 40, 80, 160]
SETS = {"train": TRAIN_ROOMS, **{h: [h] for h in HELDOUT_ROOMS}}
PAIRS = [("check", "no_memory"), ("check_k2", "check"), ("check_k4", "check"),
         ("both_cues", "check"), ("both_cues_k2", "check_k2"), ("both_cues_k2", "both_cues"),
         ("both_cues_k2", "check"),
         ("both_tiebreak", "check"), ("both_tiebreak_k2", "check_k2")]

_FE = None


def settings():
    s = json.load(open(RESULTS / "tables_summary.json"))
    return s["ild_edge_used_db"], s["noise_scale"]["ratio_used_db_per_us"]


def _init():
    global _FE
    _FE = TableFrontEnd({n: load_table(n)[:2] for n in ALL_TABLES if n != ECHO_FREE})


def task(args):
    set_name, sigma, n_ep, edge, ratio = args
    env = SoundEnv(_FE, SETS[set_name], sigma_itd_us=sigma, sigma_ild_db=ratio * sigma,
                   seed=0, eval_seed=EVAL_SEED)
    rules = [RandomRule(agent_rng(7)), DeclareNowRule(), OracleRule(env), NoMemoryRule(),
             CheckRule(1), CheckRule(2), CheckRule(4),
             BothCuesRule(edge, 1), BothCuesRule(edge, 2), BothCuesRule(edge, 4),
             BothCuesTiebreakRule(edge, 1), BothCuesTiebreakRule(edge, 2)]
    out, recs = {}, {}
    t0 = time.perf_counter()
    for r in rules:
        m = harness.evaluate(env, r, "test", n_ep, keep_episodes=True)
        recs[r.name] = m.pop("_rec")
        out[r.name] = m
    diffs = {}
    for a, b in PAIRS:
        d = {}
        for scale in (100.0, 1000.0):
            x = harness.returns_for_scale(recs[a], scale) - harness.returns_for_scale(recs[b], scale)
            d[f"r{int(scale)}"] = [float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))]
        ca = (recs[a][:, 5] >= 0) & (recs[a][:, 5] <= 1)
        cb = (recs[b][:, 5] >= 0) & (recs[b][:, 5] <= 1)
        start = recs[a][:, 0]
        d["completion_diff_by_dir"] = [round(float(ca[start == k].mean() - cb[start == k].mean()), 4)
                                       for k in range(40)]
        x = harness.returns_for_scale(recs[a], 1000.0) - harness.returns_for_scale(recs[b], 1000.0)
        d["r1000_by_dir_contribution"] = [round(float(x[start == k].sum() / len(x)), 3) for k in range(40)]
        diffs[f"{a} - {b}"] = d
    return set_name, sigma, out, diffs, time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    edge, ratio = settings()
    jobs = [(s, sg, a.episodes, edge, ratio) for s in SETS for sg in SIGMAS]
    res = {"ild_edge_db": edge, "ratio_db_per_us": ratio, "episodes": a.episodes, "eval_seed": EVAL_SEED,
           "sets": {k: v for k, v in SETS.items()}, "cells": {}, "paired": {}, "seconds": {}}
    t0 = time.perf_counter()
    with get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        for s, sg, out, diffs, secs in pool.imap_unordered(task, jobs):
            res["cells"][f"{s}|{sg}"] = out
            res["paired"][f"{s}|{sg}"] = diffs
            res["seconds"][f"{s}|{sg}"] = secs
            print(f"{s} sigma {sg}: check {out['check']['return_1000']:.1f} both {out['both_cues']['return_1000']:.1f} "
                  f"bothk2 {out['both_cues_k2']['return_1000']:.1f} ({secs:.0f}s, {time.perf_counter()-t0:.0f}s)", flush=True)
    json.dump(res, open(RESULTS / "rules_summary.json", "w"))
