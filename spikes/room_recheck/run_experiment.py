"""Runs every hand-written rule on every front end and noise level. Balanced starts, spec seeding.

    .venv/bin/python spikes/room_recheck/run_experiment.py [--per-direction 500] [--jobs 3]

Writes spikes/room_recheck/results/episodes.npz (per-episode records, int8).
Returns for both rewards are computed afterwards by analyze.py from the same episodes.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from rules import RULE_NAMES, make_rules, run_episode  # noqa: E402
from soundloc.env import FormulaFrontEnd, SoundEnv  # noqa: E402
from soundloc.table import load_table  # noqa: E402

TABLE_DIR = REPO / ".cache" / "room_recheck"
FRONT_ENDS = ["formula", "anechoic", "r0"]
TABLE_FILES = {"anechoic": "anechoic__white50__points.npz", "r0": "r0__white50__points.npz"}
SIGMAS_US = [0.0, 10.0, 20.0, 40.0, 80.0, 160.0]
EVAL_SEED = 20261116  # the example run config's eval_seed (interfaces.md section 2)
SEED = 7
STEP_LIMIT, DECLARE_SCALE, STEP_COST = 50, 1000.0, 1.0


def make_front_end(name):
    if name == "formula":
        return FormulaFrontEnd(0.18, 343.0)
    return load_table(TABLE_DIR / TABLE_FILES[name])


def run_job(args):
    fe_name, sigma, n_episodes = args
    t0 = time.perf_counter()
    env = SoundEnv(
        make_front_end(fe_name),
        {"sigma_us": sigma, "step_limit": STEP_LIMIT, "declare_scale": DECLARE_SCALE,
         "step_cost": STEP_COST, "train_start_rule": "uniform"},
        seed=SEED, eval_seed=EVAL_SEED,
    )
    rules = make_rules()
    out = np.empty((len(rules), 3, n_episodes), dtype=np.int8)
    for ri, rule in enumerate(rules):
        for ep in range(n_episodes):
            n_act, n_lis, err, ret = run_episode(env, rule, "test", ep)
            out[ri, :, ep] = (n_act, n_lis, err)
            # the return the environment paid must equal the one recomputed from the record
            expect = (DECLARE_SCALE * (1 - err / 20) if err >= 0 else 0.0) - STEP_COST * n_act
            assert abs(ret - expect) < 1e-6, (fe_name, sigma, rule.name, ep, ret, expect)
    return fe_name, sigma, out, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-direction", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--front-ends", nargs="+", default=FRONT_ENDS)
    ap.add_argument("--out", default=str(HERE / "results" / "episodes.npz"))
    args = ap.parse_args()
    n_episodes = 40 * args.per_direction
    jobs = [(fe, s, n_episodes) for fe in args.front_ends for s in SIGMAS_US]
    data = np.empty((len(args.front_ends), len(SIGMAS_US), len(RULE_NAMES), 3, n_episodes), dtype=np.int8)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for fe, s, out, dt in pool.imap_unordered(run_job, jobs):
            data[args.front_ends.index(fe), SIGMAS_US.index(s)] = out
            print(f"  {fe:9s} sigma {s:5.0f}: {dt:6.1f} s  (total {time.perf_counter() - t0:6.1f} s)", flush=True)
    labels = {
        "axes": ["front_end", "sigma_us", "rule", "field", "episode_idx"],
        "front_end": args.front_ends, "sigma_us": SIGMAS_US, "rule": RULE_NAMES,
        "field": ["n_actions", "n_listens", "error_steps (-1 = step limit reached)"],
        "split": "test", "eval_seed": EVAL_SEED, "agent_seed": SEED, "per_direction": args.per_direction,
        "step_limit": STEP_LIMIT, "step_cost": STEP_COST,
        "note": "starting direction of episode i is i mod 40 (grid steps, counter-clockwise from the nose)",
    }
    np.savez_compressed(args.out, data=data, labels_json=np.array(json.dumps(labels)))
    print(f"wrote {args.out} in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
