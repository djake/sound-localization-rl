"""Paired comparison of E1 (SARSA) and E5 (Q-learning): run i of each setting faces the same
episodes, so compare run by run. Reads only committed-format summaries."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

RUNS = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
SETTINGS = ["alpha0.01_epsilon0.1", "alpha0.01_epsilon0.3", "alpha0.1_epsilon0.1", "alpha0.1_epsilon0.3"]
KEYS = ["completion", "actions_relative_to_oracle", "mean_return", "timeout_rate"]


def load(exp):
    out = []
    for f in sorted((RUNS / exp).glob("run_*/summary.json")):
        s = json.loads(f.read_text())
        t = s["test_all_rooms"]
        out.append({k: t[k] for k in KEYS} | {"wall_min": s["wall_time_s"] / 60,
                                              "best": s["best_checkpoint"],
                                              "val_min_return": min(v["mean_return"] for k, v in s["validation"].items() if int(k) >= 200_000)})
    return out


for setting in SETTINGS:
    sarsa, q = load(f"E1_{setting}"), load(f"E5_{setting}")
    n = min(len(sarsa), len(q))
    print(f"\n{setting}: {len(sarsa)} SARSA runs, {len(q)} Q-learning runs")
    for k in KEYS:
        a = np.array([r[k] for r in sarsa[:n]]); b = np.array([r[k] for r in q[:n]])
        diff = b - a
        p = wilcoxon(b, a).pvalue if n >= 6 and np.any(diff != 0) else float("nan")
        print(f"  {k:28s} SARSA median {np.median(a):8.3f} [{a.min():.3f}–{a.max():.3f}]  "
              f"Q median {np.median(b):8.3f} [{b.min():.3f}–{b.max():.3f}]  Q−S median {np.median(diff):+.3f}  "
              f"Q higher in {int(np.sum(diff > 0))}/{n}  p={p:.3g}")
    for name, runs in (("SARSA", sarsa), ("Q", q)):
        late_collapses = sum(r["val_min_return"] < 500 for r in runs)
        print(f"  {name}: runs whose validation return fell below 500 after 200k episodes: {late_collapses}; "
              f"best checkpoint median {int(np.median([r['best'] for r in runs])):,}; wall median {np.median([r['wall_min'] for r in runs]):.1f} min")
