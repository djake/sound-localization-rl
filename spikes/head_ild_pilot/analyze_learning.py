"""Summarise the learning runs: final numbers, episodes to reach the best rule, H2/H3/H4
views, and the learning-curve figure. Needs run_learning.py and run_rules.py outputs.

    .venv/bin/python spikes/head_ild_pilot/analyze_learning.py [n_episodes]

Writes results/learning_summary.json, results/learning_curves.npz, fig_learning_curves.png.
"""
import json
import sys
from collections import defaultdict

import numpy as np

from common import CACHE, HERE, RESULTS, TRAIN_ROOMS, load_table, ALL_TABLES, ECHO_FREE
from scaffold import harness
from scaffold.baselines import BothCuesRule, CheckRule, NoMemoryRule
from scaffold.env import SoundEnv, TableFrontEnd

N_EP = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
SUF = "" if N_EP == 400000 else f"_{N_EP // 1000}k"
RULES_FOR_BEST = ["no_memory", "check", "check_k2", "check_k4", "both_cues", "both_cues_k2", "both_cues_k4"]

rules = json.load(open(RESULTS / "rules_summary.json"))
edge, ratio = rules["ild_edge_db"], rules["ratio_db_per_us"]

# best rule on the SAME 1,000 validation episodes the curves use
fe = TableFrontEnd({n: load_table(n)[:2] for n in ALL_TABLES if n != ECHO_FREE})
val_rules = {}
for sg in (20, 80):
    env = SoundEnv(fe, TRAIN_ROOMS, sigma_itd_us=sg, sigma_ild_db=ratio * sg, seed=0, eval_seed=20261116)
    val_rules[sg] = {r.name: harness.evaluate(env, r, "val", 1000)["return_1000"]
                     for r in (NoMemoryRule(), CheckRule(1), CheckRule(2), CheckRule(4),
                               BothCuesRule(edge, 1), BothCuesRule(edge, 2), BothCuesRule(edge, 4))}

runs = defaultdict(list)
for f in sorted((CACHE / "learn").glob(f"*_n{N_EP}.json")):
    d = json.load(open(f))
    sp = d["spec"]
    runs[(sp["state"], sp["algo"], sp["sigma"])].append(d)

summary, curves = {}, {}
for (st, al, sg), ds in sorted(runs.items()):
    cell = f"{st}|{al}|{sg}"
    test_rules = rules["cells"][f"train|{sg}"]
    best_rule = max(RULES_FOR_BEST, key=lambda r: test_rules[r]["return_1000"])
    best_test = test_rules[best_rule]["return_1000"]
    vbest_name = max(val_rules[sg], key=val_rules[sg].get)
    vbest = val_rules[sg][vbest_name]
    x = np.array([c["train_episodes"] for c in ds[0]["curve"]])
    Y = np.array([[c["return_1000"] for c in d["curve"]] for d in ds])
    curves[cell] = Y
    reach = []
    for y in Y:
        sm = np.convolve(y, np.ones(3) / 3, mode="valid")
        hit = np.nonzero(sm >= vbest - 2)[0]
        reach.append(int(x[hit[0] + 2]) if len(hit) else None)
    fin = lambda key, s="train": np.array([d["final"][s][key] for d in ds])  # noqa: E731
    ret = fin("return_1000")
    rec = dict(
        n_seeds=len(ds), best_rule_test=best_rule, best_rule_test_return=best_test,
        best_rule_val=vbest_name, best_rule_val_return=vbest,
        final_return_median=float(np.median(ret)), final_return_mean=float(ret.mean()),
        final_return_sd=float(ret.std(ddof=1)) if len(ret) > 1 else 0.0,
        final_return_min=float(ret.min()), final_return_max=float(ret.max()),
        final_minus_best_rule_median=float(np.median(ret) - best_test),
        seeds_at_or_above_best_rule_minus2=int(np.sum(ret >= best_test - 2)),
        reach_best_rule_val=[r for r in reach],
        reach_median=(float(np.median([r for r in reach if r is not None])) if any(r is not None for r in reach) else None),
        reach_n_seeds=int(sum(r is not None for r in reach)),
        listens_median=float(np.median(fin("n_listens"))),
        completion_median=float(np.median(fin("completion"))),
        timeout_median=float(np.median(fin("timeout"))),
        completion_near_ahead_median=float(np.median(fin("completion_near_ahead"))),
        completion_near_behind_median=float(np.median(fin("completion_near_behind"))),
        completion_behind_median=float(np.median(fin("completion_behind"))),
        turn_before_declare_first_centered_median=float(np.median(fin("turn_before_declare_when_first_centered"))),
        turn_before_declare_first_centered_min=float(np.min(fin("turn_before_declare_when_first_centered"))),
        first_centered_greedy_actions=[d["first_centered_greedy_action"] for d in ds],
        last_200k_curve_change_median=float(np.median(Y[:, -1] - Y[:, np.searchsorted(x, N_EP // 2)])),
        last_100k_mean_minus_prev_100k=float(np.median(Y[:, x > N_EP - 100000].mean(1) - Y[:, (x > N_EP - 200000) & (x <= N_EP - 100000)].mean(1))),
        seconds_total_median=float(np.median([d["seconds_total"] for d in ds])),
        seconds_train_median=float(np.median([d["seconds_train"] for d in ds])),
        completion_by_dir_median=np.median(np.array([d["final"]["train"]["completion_by_dir"] for d in ds]), 0).round(3).tolist(),
        listens_by_dir_median=np.median(np.array([d["final"]["train"]["listens_by_dir"] for d in ds]), 0).round(2).tolist(),
    )
    for h in ("H1", "H2", "H3"):
        rh = fin("return_1000", h)
        rule_h = rules["cells"][f"{h}|{sg}"][best_rule]["return_1000"]
        rec[f"{h}_return_median"] = float(np.median(rh))
        rec[f"{h}_drop_median"] = float(np.median(ret - rh))
        rec[f"{h}_best_rule_return"] = rule_h
        rec[f"{h}_minus_best_rule_median"] = float(np.median(rh) - rule_h)
        rec[f"{h}_completion_median"] = float(np.median(fin("completion", h)))
        rec[f"{h}_listens_median"] = float(np.median(fin("n_listens", h)))
    summary[cell] = rec
    print(cell, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()
                 if not isinstance(v, list)}, flush=True)

json.dump(dict(n_episodes=N_EP, val_rules=val_rules, cells=summary), open(RESULTS / f"learning_summary{SUF}.json", "w"), indent=1)
np.savez_compressed(RESULTS / f"learning_curves{SUF}.npz", x=x, **{k.replace("|", "_"): v for k, v in curves.items()})

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
col = {"B|q": "#1f77b4", "B|sarsa": "#aec7e8", "BI|q": "#d62728", "BI|sarsa": "#ff9896"}
for ax, sg in zip(axes, (20, 80)):
    for key, c in col.items():
        cell = f"{key}|{sg}"
        if cell not in curves:
            continue
        Y = curves[cell]
        ax.plot(x / 1000, np.median(Y, 0), color=c, label=f"{key.replace('|', ' ')} (median of {len(Y)} seeds)")
        ax.fill_between(x / 1000, Y.min(0), Y.max(0), color=c, alpha=0.15)
    for rn, ls in (("check", ":"), ("both_cues_k2", "--"), (max(val_rules[sg], key=val_rules[sg].get), "-.")):
        ax.axhline(val_rules[sg][rn], color="grey", ls=ls, lw=1, label=f"rule {rn} ({val_rules[sg][rn]:.0f})")
    ax.set_ylim(max(800, ax.get_ylim()[0]), 1000)
    ax.set_title(f"Greedy validation return, training rooms, σ_ITD = {sg} µs")
    ax.set_xlabel("training episodes (thousands)")
    ax.set_ylabel("return (reward ×10)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig((HERE / "fig_learning_curves.png" if not SUF else CACHE / f"fig_learning_curves{SUF}.png"), dpi=120)
print("done")
