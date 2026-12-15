"""Tabular Sarsa (E8) and deep Sarsa (E11) in rooms they never trained in (spec §3.1, D69).

Nothing is trained here. Each run's best checkpoint, chosen on validation in the training rooms, and
its final policy play the test episodes in four other rooms. These have the same head, sound and
source distance as the training rooms, with other wall materials; ho3 is also a little smaller. The
test episodes start the same way in every room, so the rooms and the agents can be compared.

    uv run python -m soundloc.experiments.unseen_rooms --workers <worker processes>

Each run gets an unseen_rooms.json, and each experiment one across its runs. Runs already scored are
skipped.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from soundloc.experiments.e8 import E8
from soundloc.experiments.e11 import E11
from soundloc.harness.experiment import Experiment
from soundloc.harness.final_test import score_policy
from soundloc.harness.stats import SCALAR_METRICS, across_runs
from soundloc.harness.train import RUNS_DIR, run_dir

UNSEEN_ROOMS = ("ho1__white50__kemar", "ho2__white50__kemar", "ho3__white50__kemar", "ho4__white50__kemar")
AGENTS = [*E8, *E11]
POLICIES = ("policy_best", "policy_final")


def _score_run(experiment: Experiment, run_idx: int, runs_dir: Path) -> None:
    path = run_dir(experiment, run_idx, runs_dir=runs_dir) / "unseen_rooms.json"
    if not path.exists():
        path.write_text(json.dumps({
            policy: score_policy(experiment, run_idx, policy=f"{policy}.npz", rooms=UNSEEN_ROOMS, runs_dir=runs_dir) for policy in POLICIES
        }, indent=2) + "\n")


def score_in_unseen_rooms(experiments: list[Experiment], *, workers: int, runs_dir: Path) -> None:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_score_run, experiment, run_idx, runs_dir)
            for experiment in experiments for run_idx in range(experiment.n_runs)
        ]
        for future in futures:
            future.result()  # raises here if scoring failed

    for experiment in experiments:
        runs = [
            json.loads((run_dir(experiment, run_idx, runs_dir=runs_dir) / "unseen_rooms.json").read_text())
            for run_idx in range(experiment.n_runs)
        ]
        path = runs_dir / experiment.name / "unseen_rooms.json"
        path.write_text(json.dumps({"experiment": experiment.name, "n_runs": experiment.n_runs} | {
            policy: {
                "test": {
                    room: {name: across_runs([run[policy]["test"][room][name] for run in runs]) for name in SCALAR_METRICS}
                    for room in UNSEEN_ROOMS
                },
                "test_all_rooms": {
                    name: across_runs([run[policy]["test_all_rooms"][name] for run in runs]) for name in SCALAR_METRICS
                },
            }
            for policy in POLICIES
        }, indent=2) + "\n")
        print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, required=True, help="how many runs to score at once, each in its own process")
    args = parser.parse_args()

    score_in_unseen_rooms(AGENTS, workers=args.workers, runs_dir=RUNS_DIR)


if __name__ == "__main__":
    main()
