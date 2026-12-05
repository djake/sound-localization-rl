"""Summarize the main grid and draw the learning curves. Run from the repo root:

    .venv/bin/python spikes/learning_pilot/analyze_main.py

Definitions used in RESULTS.md:
  reach(target)  first evaluation point (training episodes) at which the mean greedy
                 return over that evaluation and the next WINDOW-1 evaluations is at
                 least target - TOL. "Never" if no such point in the budget.
  final          mean over the last WINDOW evaluation points of each run.
  targets        the hand-written rules' returns on the same 1,000 evaluation episodes.
Writes results/main_summary.json and results/fig_learning_curves_sigma{20,80}.png.
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
WINDOW = 5
TOL = 2.0
STATES = ("S0", "S1", "A", "B")
ALGOS = ("q", "sarsa")
ALGO_NAME = {"q": "Q-learning", "sarsa": "SARSA"}


def reach(xs, ys, target):
    ys = np.asarray(ys)
    for i in range(len(ys) - WINDOW + 1):
        if ys[i:i + WINDOW].mean() >= target - TOL:
            return int(xs[i])
    return None


def load(group="main"):
    cells = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(RESULTS, group, "*.json"))):
        r = json.load(open(path))
        s = r["spec"]
        cells[(s["algo"], s["state"], s["sigma_us"])].append(r)
    return cells


def fmt_reach(vals):
    got = [v for v in vals if v is not None]
    never = len(vals) - len(got)
    if not got:
        return "never"
    med = np.median(got) if never == 0 else None
    lo, hi = min(got), max(got)
    s = f"{np.median(got) / 1000:.0f}k [{lo / 1000:.0f}k-{hi / 1000:.0f}k]"
    if never:
        s = f"{len(got)}/{len(vals)} seeds; " + s
    return s


def summarize(cells, base):
    rows = []
    for (algo, state, sigma), runs in sorted(cells.items(), key=lambda kv: (kv[0][2], STATES.index(kv[0][1]), kv[0][0])):
        b = base[f"{sigma:g}"]
        nm, ck, ck2, orc = (b["no_memory"]["return"], b["check"]["return"],
                            b["check_2_readings"]["return"], b["oracle"]["return"])
        r_nm, r_ck, finals, tails = [], [], [], defaultdict(list)
        for r in runs:
            xs = [m["train_episodes"] for m in r["curve"]]
            ys = [m["return"] for m in r["curve"]]
            r_nm.append(reach(xs, ys, nm))
            r_ck.append(reach(xs, ys, ck))
            last = r["curve"][-WINDOW:]
            finals.append(np.mean([m["return"] for m in last]))
            for k in ("completion", "completion_behind", "completion_ahead", "check_rate",
                      "n_listens", "n_actions", "timeout_rate", "listens_ahead", "listens_behind"):
                v = [m[k] for m in last if not (isinstance(m[k], float) and math.isnan(m[k]))]
                tails[k].append(float(np.mean(v)) if v else float("nan"))
            tails["worst_late"].append(min(m["return"] for m in last))
            # stability: evaluations after 100k episodes that fell 50+ points below no-memory
            late_all = [m["return"] for m in r["curve"] if m["train_episodes"] >= 100000]
            tails["late_dips"].append(float(sum(y < nm - 50 for y in late_all)))
            tails["late_evals"].append(float(len(late_all)))
            tails["late_min"].append(float(min(late_all)) if late_all else float("nan"))
            # leaving the "declare at once" plateau: first evaluation above 600
            esc = next((x for x, y in zip(xs, ys) if y > 600), None)
            tails["escape_499"].append(float(esc) if esc is not None else float("nan"))
            tails["plateau_499_evals"].append(float(sum(abs(y - 499) < 25 for y in ys)))
            # greedy action in the state "first reading centered, nothing else known" (index 2
            # in every builder): 0/1 = turn (the check), 2 = listen, 3 = declare
            q = r["policy_table"]["Q"][2]
            tails["first_centered_action"].append(float(int(np.argmax(q))))
        finals = np.array(finals)
        row = dict(algo=algo, state=state, sigma_us=sigma, n_seeds=len(runs),
                   n_episodes=runs[0]["n_train_episodes"],
                   no_memory=nm, check=ck, check_2=ck2, oracle=orc,
                   reach_no_memory=r_nm, reach_check=r_ck,
                   reach_no_memory_text=fmt_reach(r_nm), reach_check_text=fmt_reach(r_ck),
                   final_median=float(np.median(finals)), final_mean=float(finals.mean()),
                   final_sd=float(finals.std(ddof=1)) if len(finals) > 1 else float("nan"),
                   final_min=float(finals.min()), final_max=float(finals.max()),
                   final_frac_oracle=float(np.median(finals) / orc),
                   final_frac_check=float(np.median(finals) / ck),
                   finals=finals.round(2).tolist(),
                   seconds_total_median=float(np.median([r["seconds_total"] for r in runs])),
                   seconds_train_median=float(np.median([r["seconds_train"] for r in runs])),
                   seconds_eval_median=float(np.median([r["seconds_eval"] for r in runs])))
        for k, v in tails.items():
            row[k + "_median"] = float(np.nanmedian(v)) if not all(math.isnan(x) for x in v) else float("nan")
            row[k + "_all"] = [round(x, 4) for x in v]
        rows.append(row)
    return rows


def print_tables(rows):
    print(f"\n{'sigma':>5} {'state':>5} {'algo':>6} {'n':>3} | {'reach no-memory':>28} | {'reach check':>28} | "
          f"{'final med':>9} {'sd':>5} {'min':>6} {'max':>6} {'%orc':>5} {'%chk':>5} | {'compl':>5} {'behind':>6} "
          f"{'check':>5} {'listen':>6} {'tmout':>5} {'worst':>6}")
    for r in rows:
        print(f"{r['sigma_us']:5g} {r['state']:>5} {r['algo']:>6} {r['n_seeds']:3d} | {r['reach_no_memory_text']:>28} | "
              f"{r['reach_check_text']:>28} | {r['final_median']:9.1f} {r['final_sd']:5.1f} {r['final_min']:6.1f} "
              f"{r['final_max']:6.1f} {100 * r['final_frac_oracle']:5.1f} {100 * r['final_frac_check']:5.1f} | "
              f"{r['completion_median']:5.3f} {r['completion_behind_median']:6.2f} {r['check_rate_median']:5.2f} "
              f"{r['n_listens_median']:6.2f} {r['timeout_rate_median']:5.3f} {r['worst_late_median']:6.1f}")


def seeds_needed(rows):
    """Seeds per cell for an 80%-power, 5%-level two-sided comparison of two cells'
    mean final return: n = 2 * ((1.96 + 0.84) * sd / delta)^2, using each sigma's
    median seed-to-seed sd over the cells that learned (final >= no-memory - 20)."""
    out = {}
    for sigma in sorted({r["sigma_us"] for r in rows}):
        sds = [r["final_sd"] for r in rows if r["sigma_us"] == sigma and r["final_median"] >= r["no_memory"] - 20
               and not math.isnan(r["final_sd"])]
        sds_all = [r["final_sd"] for r in rows if r["sigma_us"] == sigma and not math.isnan(r["final_sd"])]
        sd = float(np.median(sds)) if sds else float("nan")
        out[f"{sigma:g}"] = dict(median_sd_learned=sd, sds_all=[round(x, 2) for x in sds_all],
                                 n_for_delta={str(d): math.ceil(2 * ((1.96 + 0.84) * sd / d) ** 2)
                                              for d in (2, 5, 10, 25)} if sds else None)
    print("\nseeds needed per cell (80% power, 5% level):", json.dumps(out, indent=1))
    return out


def plot(cells, base, sigma, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"q": "#2a78d6", "sarsa": "#eb6834"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    b = base[f"{sigma:g}"]
    refs = [("oracle", b["oracle"]["return"], ":"), ("check", b["check"]["return"], "--"),
            ("no memory", b["no_memory"]["return"], "-.")]
    if sigma >= 80:
        refs.insert(1, ("check + 2 readings", b["check_2_readings"]["return"], (0, (5, 1, 1, 1))))
    ylim = (900, 995) if sigma < 50 else (870, 975)
    if abs(b["oracle"]["return"] - b["check"]["return"]) < 3:    # labels would overlap
        refs = [("", b["oracle"]["return"], ":"), ("check / oracle", b["check"]["return"], "--")] + refs[2:]
    for ax, state in zip(axes.flat, STATES):
        for algo in ALGOS:
            runs = cells.get((algo, state, float(sigma)), [])
            if not runs:
                continue
            xs = np.array([m["train_episodes"] for m in runs[0]["curve"]])
            Y = np.array([[m["return"] for m in r["curve"]] for r in runs])
            keep = xs > 0                      # log x-axis: drop the untrained point
            xs, Y = xs[keep], Y[:, keep]
            med = np.median(Y, axis=0)
            q25, q75 = np.percentile(Y, [25, 75], axis=0)
            ax.fill_between(xs / 1000, q25, q75, color=colors[algo], alpha=0.18, linewidth=0)
            ax.plot(xs / 1000, med, color=colors[algo], linewidth=2,
                    label=f"{ALGO_NAME[algo]} (median, {len(runs)} seeds)")
        for name, y, ls in refs:
            if not (ylim[0] <= y <= ylim[1]):
                continue
            ax.axhline(y, color="#52514e", linewidth=1, linestyle=ls)
            ax.text(xs[-1] / 1000 if runs else 1, y, f" {name}", color="#52514e", fontsize=8,
                    va="bottom" if name.startswith("check +") else ("top" if name == "check" and sigma >= 80 else "center"),
                    ha="left")
        ax.set_title(f"State {state}", fontsize=11, loc="left")
        ax.set_ylim(*ylim)
        ax.set_xscale("log")
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("training episodes (thousands, log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("greedy evaluation return")
    axes[1, 1].legend(loc="lower right", fontsize=9, frameon=False)
    fig.suptitle(f"Greedy evaluation return vs training, sigma = {sigma:g} us. Line = median of seeds, "
                 f"band = middle half of seeds.\nZoomed: values below {ylim[0]} are off the bottom "
                 f"(includes the 499 declare-at-once plateau and -50 timeouts).", fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.93, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    base = json.load(open(os.path.join(RESULTS, "baselines.json")))
    cells = load("main")
    rows = summarize(cells, base)
    print_tables(rows)
    print(f"\n{'sigma':>5} {'state':>5} {'algo':>6} | {'escape499 med':>13} {'plateau evals':>13} | "
          f"{'late dips (all seeds)':>22} {'late min med':>12} | {'listens ahead':>13} {'listens behind':>14} "
          f"{'actions':>7}")
    for r in rows:
        print(f"{r['sigma_us']:5g} {r['state']:>5} {r['algo']:>6} | {r['escape_499_median']:13.0f} "
              f"{r['plateau_499_evals_median']:13.1f} | {int(sum(r['late_dips_all'])):>10d} of "
              f"{int(sum(r['late_evals_all'])):<10d} {r['late_min_median']:12.1f} | "
              f"{r['listens_ahead_median']:13.2f} {r['listens_behind_median']:14.2f} {r['n_actions_median']:7.2f}")
    need = seeds_needed(rows)
    # compact copy of every learning curve and final Q-table (the per-run JSONs are large)
    pack = {}
    for (algo, state, sigma), runs in cells.items():
        key = f"{algo}_{state}_s{sigma:g}"
        runs = sorted(runs, key=lambda r: r["spec"]["seed"])
        pack[key + "__seeds"] = np.array([r["spec"]["seed"] for r in runs], dtype=np.int16)
        pack[key + "__x"] = np.array([m["train_episodes"] for m in runs[0]["curve"]], dtype=np.int32)
        for k in ("return", "completion", "n_listens", "n_actions", "timeout_rate", "completion_behind",
                  "check_rate"):
            pack[f"{key}__{k}"] = np.array([[m[k] for m in r["curve"]] for r in runs], dtype=np.float32)
        pack[key + "__Q"] = np.array([r["policy_table"]["Q"] for r in runs], dtype=np.float32)
    np.savez_compressed(os.path.join(RESULTS, "main_curves.npz"), **pack)
    with open(os.path.join(RESULTS, "main_summary.json"), "w") as f:
        json.dump({"rows": rows, "seeds_needed": need, "window": WINDOW, "tol": TOL}, f, indent=1)
    if "--no-plot" not in sys.argv:
        for sigma in (20, 80):
            plot(cells, base, sigma, os.path.join(RESULTS, f"fig_learning_curves_sigma{sigma}.png"))


if __name__ == "__main__":
    main()
