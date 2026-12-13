"""Mean return per training episode (while exploring), SARSA vs Q-learning, by phase of the schedule.
train_summary.npz is gitignored, so rerun E1 and E5 locally first (rerun.py). Run from the repo root:
    uv run python spikes/sarsa_vs_q_learning/online.py E1_RERUN_DIR E5_RERUN_DIR
E5_RERUN_DIR defaults to runs/, which works only where E5 was run locally."""
import json, glob, sys
import numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
NEW = Path(sys.argv[1])  # E1 rerun made with rerun.py, which keeps train_summary.npz
NEW_E5 = Path(sys.argv[2] if len(sys.argv) > 2 else "runs")
# Each rerun must match the committed runs exactly.
for exp, root in (("E1", NEW), ("E5", NEW_E5)):
    same = sum(json.loads((root / f.split("/", 1)[1]).read_text())["validation"] == json.load(open(f))["validation"]
               for f in glob.glob(f"runs/{exp}_*/run_*/summary.json"))
    print(f"{exp} logs in {root} match the committed validation curves in {same}/120 runs")
S = ["alpha0.01_epsilon0.1", "alpha0.01_epsilon0.3", "alpha0.1_epsilon0.1", "alpha0.1_epsilon0.3"]
phases = [("0-50k", 0, 50_000), ("50-200k (ε falling)", 50_000, 200_000), ("200-400k (ε at 0.01)", 200_000, 400_000)]
def load(root, exp):
    out = []
    for r in range(30):
        z = np.load(root / exp / f"run_{r:02d}" / "train_summary.npz")
        out.append({k: z[k] for k in ("episode_return", "declared", "error_steps", "n_actions")})
    return out
for st in S:
    a, b = load(NEW, f"E1_{st}"), load(NEW_E5, f"E5_{st}")
    print(f"\n{st}: mean return per training episode (while exploring)")
    for name, lo, hi in phases:
        x = np.array([r["episode_return"][lo:hi].mean() for r in a]); y = np.array([r["episode_return"][lo:hi].mean() for r in b])
        tx = np.array([(~r["declared"][lo:hi]).mean() for r in a]); ty = np.array([(~r["declared"][lo:hi]).mean() for r in b])
        print(f"  {name:22s} SARSA {np.median(x):7.1f}  Q {np.median(y):7.1f}  SARSA higher in {int(np.sum(x > y))}/30 (p={wilcoxon(x, y).pvalue:.1g})"
              f"   timeouts SARSA {np.median(tx):.3f} Q {np.median(ty):.3f}")
