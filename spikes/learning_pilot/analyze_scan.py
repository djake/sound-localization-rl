"""Summarize a hyperparameter scan. Run from the repo root:

    .venv/bin/python spikes/learning_pilot/analyze_scan.py scan1
    .venv/bin/python spikes/learning_pilot/analyze_scan.py scan2

For each setting it reports, across the scan seeds:
  late     mean greedy return over the last 10 evaluation points (last 50,000 episodes)
  worst    the lowest of those 10 evaluations (a stability check)
  hit_nm   share of those evaluations at or above the no-memory rule's return - 2
  hit_ck   share at or above the check rule's return - 2
and writes results/<group>_summary.json.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
TOL = 2.0
LAST = 10


def main(group):
    base = json.load(open(os.path.join(RESULTS, "baselines.json")))
    cells = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(RESULTS, group, "*.json"))):
        r = json.load(open(path))
        s = r["spec"]
        key = (s["algo"], s["state"], s["sigma_us"], json.dumps(s["hp"], sort_keys=True))
        cells[key].append(r)
    rows = []
    for (algo, state, sigma, hp_json), runs in cells.items():
        b = base[f"{sigma:g}"]
        nm, ck = b["no_memory"]["return"], b["check"]["return"]
        late, worst, hit_nm, hit_ck, listens = [], [], [], [], []
        for r in runs:
            tail = np.array([m["return"] for m in r["curve"][-LAST:]])
            late.append(tail.mean())
            worst.append(tail.min())
            hit_nm.append((tail >= nm - TOL).mean())
            hit_ck.append((tail >= ck - TOL).mean())
            listens.append(np.mean([m["n_listens"] for m in r["curve"][-LAST:]]))
        hp = json.loads(hp_json)
        rows.append(dict(algo=algo, state=state, sigma_us=sigma, hp=hp, n_seeds=len(runs),
                         late_median=float(np.median(late)), late_min=float(np.min(late)),
                         worst_median=float(np.median(worst)), hit_nm=float(np.mean(hit_nm)),
                         hit_ck=float(np.mean(hit_ck)), listens=float(np.mean(listens)),
                         no_memory=nm, check=ck))
    rows.sort(key=lambda r: (r["algo"], r["state"], r["sigma_us"], -r["late_median"]))
    last = None
    for r in rows:
        head = (r["algo"], r["state"], r["sigma_us"])
        if head != last:
            print(f"\n{r['algo']} / state {r['state']} / sigma {r['sigma_us']:g}   "
                  f"(no memory {r['no_memory']:.1f}, check {r['check']:.1f})")
            print(f"  {'alpha':>12} {'eps':>10} {'q0':>5} | {'late':>6} {'lowest seed':>11} "
                  f"{'worst':>6} {'hit_nm':>6} {'hit_ck':>6} {'listens':>7} seeds")
            last = head
        hp = r["hp"]
        a = f"{hp['alpha_start']:g}" + ("" if hp["alpha_end"] == hp["alpha_start"] else f">{hp['alpha_end']:g}")
        e = f"{hp['eps_start']:g}" + ("" if hp["eps_end"] == hp["eps_start"] else f">{hp['eps_end']:g}")
        print(f"  {a:>12} {e:>10} {hp['q_init']:5g} | {r['late_median']:6.1f} {r['late_min']:11.1f} "
              f"{r['worst_median']:6.1f} {r['hit_nm']:6.2f} {r['hit_ck']:6.2f} {r['listens']:7.2f} "
              f"{r['n_seeds']}")
    with open(os.path.join(RESULTS, f"{group}_summary.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
