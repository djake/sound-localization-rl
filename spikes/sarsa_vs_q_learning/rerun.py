"""Rerun E1 or E5 into another folder so its training logs (train_summary.npz, gitignored) exist
locally. The runner skips any run that already has summary.json, so rerunning into runs/ does nothing
in a fresh clone. The runs are deterministic: online.py checks each rerun against the committed
validation curves.
    uv run python spikes/sarsa_vs_q_learning/rerun.py E1 OUT_DIR --workers N"""
import argparse
from pathlib import Path

from soundloc.experiments.e1 import E1
from soundloc.experiments.e5 import E5
from soundloc.harness.experiments import do_experiments

parser = argparse.ArgumentParser()
parser.add_argument("experiment", choices=["E1", "E5"])
parser.add_argument("out", type=Path)
parser.add_argument("--workers", type=int, required=True)
args = parser.parse_args()
do_experiments(E1 if args.experiment == "E1" else E5, workers=args.workers, runs_dir=args.out)
