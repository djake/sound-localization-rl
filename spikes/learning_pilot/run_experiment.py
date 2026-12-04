"""Experiment driver for the learning pilot. Run from the repo root:

    .venv/bin/python spikes/learning_pilot/run_experiment.py baselines
    .venv/bin/python spikes/learning_pilot/run_experiment.py timing
    .venv/bin/python spikes/learning_pilot/run_experiment.py scan1   # step size x initial values
    .venv/bin/python spikes/learning_pilot/run_experiment.py scan2   # exploration and decay
    .venv/bin/python spikes/learning_pilot/run_experiment.py main    # the full grid

This script is the only place that joins the scaffolding to the throwaway
algorithms, and it does so through the agent interface. Each run writes one
JSON file as soon as it finishes, so a stopped job keeps its finished runs and
a restarted job skips them.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from scaffold import harness  # noqa: E402
from scaffold.baselines import (NoMemoryRule, CheckRule, RandomRule, DeclareNowRule)  # noqa: E402
from scaffold.env import SoundEnv, EnvConfig, FormulaFrontEnd  # noqa: E402
from scaffold.seeding import agent_rng  # noqa: E402
from scaffold.states import make_state_builder  # noqa: E402

EVAL_SEED = 20261116          # the example value in spec/components/interfaces.md
RESULTS = os.path.join(HERE, "results")
WORKERS = 3

# Hyperparameters chosen by the scan (see RESULTS.md). Filled in after scan2.
CHOSEN_HP = dict(alpha_start=0.01, alpha_end=0.001, eps_start=0.1, eps_end=0.01, q_init=1000.0,
                 decay_episodes=200000)


def make_agent(algo, state, seed, hp, n_episodes):
    """The one place the throwaway algorithms are imported."""
    from throwaway_algorithms.tabular_td import TabularTD
    hp = dict(hp)
    decay = hp.pop("decay_episodes", None) or n_episodes
    return TabularTD(make_state_builder(state), algo, agent_rng(seed), decay_episodes=decay, **hp)


def run_one(spec):
    path = os.path.join(RESULTS, spec["group"], spec["name"] + ".json")
    if os.path.exists(path):
        return spec["name"], 0.0, None
    t0 = time.perf_counter()
    env = SoundEnv(FormulaFrontEnd(), EnvConfig(sigma_us=spec["sigma_us"]), spec["seed"], EVAL_SEED)
    agent = make_agent(spec["algo"], spec["state"], spec["seed"], spec["hp"], spec["n_episodes"])
    out = harness.train(env, agent, spec["n_episodes"], eval_points=spec.get("eval_points"))
    out["spec"] = spec
    out["policy_table"] = agent.policy_table()
    out["seconds_total"] = time.perf_counter() - t0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    os.replace(tmp, path)
    return spec["name"], out["seconds_total"], out["curve"][-1]["return"] if out["curve"] else None


def run_many(specs, group):
    os.makedirs(os.path.join(RESULTS, group), exist_ok=True)
    log_path = os.path.join(RESULTS, group, "progress.txt")
    t0 = time.perf_counter()
    done = 0
    with mp.Pool(WORKERS) as pool, open(log_path, "a") as log:
        log.write(f"--- start {time.strftime('%Y-%m-%d %H:%M:%S')}: {len(specs)} runs, {WORKERS} workers\n")
        log.flush()
        for name, secs, final in pool.imap_unordered(run_one, specs):
            done += 1
            msg = (f"{done}/{len(specs)} {name} {secs:.1f}s final_return="
                   f"{'skip' if final is None else round(final, 1)} "
                   f"elapsed={time.perf_counter() - t0:.0f}s")
            log.write(msg + "\n")
            log.flush()
            print(msg, flush=True)


def hp_label(hp):
    a = f"a{hp['alpha_start']:g}" + ("" if hp["alpha_end"] == hp["alpha_start"] else f"to{hp['alpha_end']:g}")
    e = f"e{hp['eps_start']:g}" + ("" if hp["eps_end"] == hp["eps_start"] else f"to{hp['eps_end']:g}")
    return f"{a}_{e}_q{hp['q_init']:g}"


def spec_for(group, algo, state, sigma, seed, n_episodes, hp, eval_points=None, tag=None):
    name = f"{algo}_{state}_s{sigma:g}_{tag or hp_label(hp)}_seed{seed}"
    return dict(group=group, name=name, algo=algo, state=state, sigma_us=float(sigma), seed=seed,
                n_episodes=n_episodes, hp=hp, eval_points=eval_points)


# ---------------------------------------------------------------- baselines
def cmd_baselines(args):
    out = {}
    for sigma in (0.0, 20.0, 40.0, 80.0):
        env = SoundEnv(FormulaFrontEnd(), EnvConfig(sigma_us=sigma), 0, EVAL_SEED)
        rules = {
            "random": RandomRule(agent_rng(0)),
            "declare_now": DeclareNowRule(),
            "no_memory": NoMemoryRule(),
            "check": CheckRule(1),
            "check_2_readings": CheckRule(2),
            "check_3_readings": CheckRule(3),
            "check_4_readings": CheckRule(4),
        }
        cell = {}
        for name, rule in rules.items():
            m = harness.evaluate(env, rule, "val", 1000, by_direction=True)
            big = harness.evaluate(env, rule, "test", 40000)
            m["large_sample"] = {k: big[k] for k in ("return", "completion", "n_actions", "n_listens",
                                                     "timeout_rate", "completion_ahead",
                                                     "completion_behind", "check_rate")}
            cell[name] = m
            print(f"sigma {sigma:5.0f}  {name:18s} val1000: return {m['return']:7.1f} complete "
                  f"{m['completion']:.3f} behind {m['completion_behind']:.2f} listens "
                  f"{m['n_listens']:.2f} | test40000: return {big['return']:7.1f} complete "
                  f"{big['completion']:.3f}", flush=True)
        cell["oracle"] = {"return": harness.oracle_returns(env, "val", 1000),
                          "large_sample": {"return": harness.oracle_returns(env, "test", 40000)}}
        print(f"sigma {sigma:5.0f}  oracle             val1000: return {cell['oracle']['return']:7.1f}")
        out[f"{sigma:g}"] = cell
    with open(os.path.join(RESULTS, "baselines.json"), "w") as f:
        json.dump(out, f, indent=1)


# ---------------------------------------------------------------- timing
def cmd_timing(args):
    """Seconds per 100,000 training episodes, one process, per state and algorithm,
    with and without the evaluation passes."""
    n = 100000
    out = {"n_episodes": n, "hp": CHOSEN_HP, "rows": [],
           "note": "single process; other jobs were running on the machine at the same time"}
    for state in ("S0", "S1", "A", "B"):
        for algo in ("q", "sarsa"):
            for sigma in (20.0, 80.0):
                env = SoundEnv(FormulaFrontEnd(), EnvConfig(sigma_us=sigma), 100, EVAL_SEED)
                agent = make_agent(algo, state, 100, CHOSEN_HP, n)
                t0 = time.perf_counter()
                r = harness.train(env, agent, n, eval_points=[])
                no_eval = time.perf_counter() - t0
                env = SoundEnv(FormulaFrontEnd(), EnvConfig(sigma_us=sigma), 100, EVAL_SEED)
                agent = make_agent(algo, state, 100, CHOSEN_HP, n)
                pts = harness.eval_schedule(n)
                t0 = time.perf_counter()
                r2 = harness.train(env, agent, n, eval_points=pts)
                with_eval = time.perf_counter() - t0
                row = dict(state=state, algo=algo, sigma_us=sigma, seconds_no_eval=no_eval,
                           seconds_with_eval=with_eval, n_evals=len(pts),
                           seconds_eval_only=r2["seconds_eval"],
                           actions_per_train_episode=r["n_train_actions"] / n,
                           train_actions_per_second=r["n_train_actions"] / no_eval)
                out["rows"].append(row)
                print(row, flush=True)
    with open(os.path.join(RESULTS, "timing.json"), "w") as f:
        json.dump(out, f, indent=1)


# ---------------------------------------------------------------- hyperparameter scan
SCAN_EPISODES = 200000
SCAN_SEEDS = (100, 101, 102)        # kept apart from the main grid's seeds 0-7


def cmd_scan1(args):
    """Step size x initial Q-value, exploration fixed at 0.1. Q-learning."""
    specs = []
    for alpha in (0.3, 0.1, 0.03, 0.01, 0.003):
        for q_init in (0.0, 500.0, 1000.0):
            hp = dict(alpha_start=alpha, alpha_end=alpha, eps_start=0.1, eps_end=0.1, q_init=q_init)
            for state, sigma in (("S1", 20), ("B", 20), ("B", 80)):
                for seed in SCAN_SEEDS:
                    specs.append(spec_for("scan1", "q", state, sigma, seed, SCAN_EPISODES, hp))
    run_many(specs, "scan1")


def cmd_scan2(args):
    """Exploration rate, and decay of exploration and step size."""
    variants = json.loads(args.variants) if args.variants else SCAN2_VARIANTS
    specs = []
    for hp in variants:
        for algo in ("q", "sarsa"):
            for state, sigma in (("S1", 20), ("A", 20), ("B", 20), ("B", 80)):
                for seed in SCAN_SEEDS:
                    specs.append(spec_for("scan2", algo, state, sigma, seed, SCAN_EPISODES, hp))
    run_many(specs, "scan2")


# Chosen after scan1: optimistic initial values (1000, just above the best possible
# return of 999) and alpha around 0.01 were best. Scan2 asks whether decaying the
# step size and/or the exploration rate helps. Decays run over the first 150,000
# episodes and then hold.
def _hp(a0, a1, e0, e1):
    return dict(alpha_start=a0, alpha_end=a1, eps_start=e0, eps_end=e1, q_init=1000.0,
                decay_episodes=150000)


SCAN2_VARIANTS = [
    _hp(0.01, 0.01, 0.1, 0.1),      # scan1's best, constant
    _hp(0.01, 0.01, 0.3, 0.01),     # more exploration early, little late
    _hp(0.01, 0.001, 0.1, 0.1),     # step size decays
    _hp(0.01, 0.001, 0.1, 0.01),    # both decay
    _hp(0.03, 0.001, 0.3, 0.01),    # faster start, both decay
]


# ---------------------------------------------------------------- main grid
def cmd_main(args):
    n = args.episodes
    specs = []
    for seed in range(args.seeds):          # seed-major order: every cell gets seed 0 first
        for sigma in (20, 80):
            for state in ("S0", "S1", "A", "B"):
                for algo in ("q", "sarsa"):
                    specs.append(spec_for("main", algo, state, sigma, seed, n, CHOSEN_HP, tag="main"))
    run_many(specs, "main")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("baselines")
    sub.add_parser("timing")
    sub.add_parser("scan1")
    s2 = sub.add_parser("scan2")
    s2.add_argument("--variants", default=None, help="JSON list of hyperparameter dicts")
    m = sub.add_parser("main")
    m.add_argument("--episodes", type=int, default=400000)
    m.add_argument("--seeds", type=int, default=16)
    args = p.parse_args()
    {"baselines": cmd_baselines, "timing": cmd_timing, "scan1": cmd_scan1,
     "scan2": cmd_scan2, "main": cmd_main}[args.cmd](args)
