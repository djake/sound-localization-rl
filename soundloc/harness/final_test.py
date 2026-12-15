"""Scoring the agent each run ended with (spec harness.md §6).

A run's own test scores its best checkpoint, chosen on validation. That shows how good the best agent
that training found is, but not whether training can be relied on to end with a good one. This scores
the final policy on the same test episodes, from the saved policy_final.npz, so finished runs don't
need training again.

    uv run python -m soundloc.harness.final_test --workers <worker processes> E8 E11

Each run gets a final_test.json, and each experiment a final_test.json across its runs. Runs already
scored are skipped.
"""
import argparse
import importlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from soundloc.agents.agent import AgentWithPolicy
from soundloc.environment import RoomName, Split
from soundloc.harness.episode import run_episode, write_episode_logs
from soundloc.harness.experiment import Experiment
from soundloc.harness.metrics import compute_metrics, load_evaluation, pool_evaluations
from soundloc.harness.stats import FAILED_TIMEOUT_RATE, SCALAR_METRICS, across_runs
from soundloc.harness.train import RUNS_DIR, run_dir


def score_policy(experiment: Experiment, run_idx: int, *, policy: str, rooms: tuple[RoomName, ...], runs_dir: Path) -> dict:
    """Score a saved policy of a finished run, policy_best.npz or policy_final.npz, on every test
    episode in the given rooms: the metrics for each room, and for every room together. The rooms need
    not be ones the agent trained in."""
    folder = run_dir(experiment, run_idx, runs_dir=runs_dir)
    spec = replace(experiment.sound_environment, test_rooms=rooms)
    sound_environment = spec.build(run_idx)
    agent = experiment.agent.build(seed=run_idx)
    assert isinstance(agent, AgentWithPolicy)
    agent.load_policy(folder / policy)

    room_names = list(dict.fromkeys(spec.training_rooms + spec.test_rooms))
    (folder / "eval").mkdir(exist_ok=True)
    evaluations = {}
    for room in spec.test_rooms:
        logs = [
            run_episode(agent, sound_environment, Split.TEST, episode_idx, greedy=True, room=room, record_trajectory=False)
            for episode_idx in range(experiment.testbed.test_episodes_per_room)
        ]
        path = folder / "eval" / f"{Path(policy).stem}_test__{room}.npz"
        write_episode_logs(path, logs, room_names=room_names, step_limit=spec.settings.step_limit)
        evaluations[room] = load_evaluation(path)
    return {
        "test": {room: compute_metrics(evaluation).as_dict() for room, evaluation in evaluations.items()},
        "test_all_rooms": compute_metrics(pool_evaluations(list(evaluations.values()))).as_dict(),
    }


def _score_run(experiment: Experiment, run_idx: int, runs_dir: Path) -> None:
    path = run_dir(experiment, run_idx, runs_dir=runs_dir) / "final_test.json"
    if not path.exists():
        result = score_policy(
            experiment, run_idx, policy="policy_final.npz", rooms=experiment.sound_environment.test_rooms, runs_dir=runs_dir,
        )
        path.write_text(json.dumps(result, indent=2) + "\n")


def score_final_policies(experiments: list[Experiment], *, workers: int, runs_dir: Path) -> None:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_score_run, experiment, run_idx, runs_dir)
            for experiment in experiments for run_idx in range(experiment.n_runs)
        ]
        for future in futures:
            future.result()  # raises here if scoring failed

    for experiment in experiments:
        runs = [
            json.loads((run_dir(experiment, run_idx, runs_dir=runs_dir) / "final_test.json").read_text())
            for run_idx in range(experiment.n_runs)
        ]
        path = runs_dir / experiment.name / "final_test.json"
        path.write_text(json.dumps({
            "experiment": experiment.name,
            "n_runs": experiment.n_runs,
            "test_all_rooms": {name: across_runs([run["test_all_rooms"][name] for run in runs]) for name in SCALAR_METRICS},
            "failed_runs": [
                run_idx for run_idx, run in enumerate(runs)
                if any(room["timeout_rate"] > FAILED_TIMEOUT_RATE for room in run["test"].values())
            ],
        }, indent=2) + "\n")
        print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", metavar="EXPERIMENT", help="which experiments to score, e.g. E8")
    parser.add_argument("--workers", type=int, required=True, help="how many runs to score at once, each in its own process")
    args = parser.parse_args()

    # E8 is the list named E8 in soundloc/experiments/e8.py.
    experiments = [
        experiment for name in args.experiments
        for experiment in getattr(importlib.import_module(f"soundloc.experiments.{name.lower()}"), name.upper())
    ]
    score_final_policies(experiments, workers=args.workers, runs_dir=RUNS_DIR)


if __name__ == "__main__":
    main()
