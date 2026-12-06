"""Summaries across runs (spec harness.md §6), and choosing the setting shown alone (§5).

Each metric is reported across runs as the median with minimum and maximum, and the mean with a
95% confidence interval from the t-distribution. Learning curves are the median and interquartile
range across runs at each validation point. Everything the report quotes is written to one file
per experiment, runs/<experiment>/summary.json, so each number can be traced to a file.

Choices read validation results only: test results never decide anything.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

from soundloc.harness.experiment import Experiment
from soundloc.harness.train import run_dir

# The metrics summarized across runs, for each test room.
SCALAR_METRICS = (
    "completion", "actions_relative_to_oracle", "mean_return", "fraction_of_oracle_return", "oracle_mean_return",
    "timeout_rate", "actions_before_declaring", "angular_error_deg", "listens_per_episode", "listen_share",
)
FRONT_BACK_METRICS = (
    "completion_front", "completion_back", "turned_before_declaring_front", "turned_before_declaring_back",
    "turned_before_declaring_first_itd_centered",
)
LEARNING_CURVE_METRICS = ("completion", "actions_relative_to_oracle", "mean_return")
# A run fails if its test timeout rate is above this in any room (spec harness.md §4). Failed
# runs are listed, and kept in every statistic.
FAILED_TIMEOUT_RATE = 0.05


def across_runs(values: list[float]) -> dict[str, float]:
    """Median, minimum, maximum, mean, and the mean's 95% confidence interval."""
    array = np.asarray(values, dtype=float)
    n_runs = len(array)
    mean = float(np.mean(array))
    if n_runs > 1:
        t_value = scipy_stats.t.ppf(0.975, n_runs - 1)
        half_width = float(t_value * np.std(array, ddof=1) / math.sqrt(n_runs))
    else:
        half_width = float("nan")
    return {
        "n_runs": n_runs,
        "median": float(np.median(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": mean,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def validation_return_at_best(experiment: Experiment, run_idx: int, *, runs_dir: Path) -> float:
    """The run's mean validation return at its chosen checkpoint, as its summary.json records it
    (computed from that checkpoint's validation file)."""
    summary = json.loads((run_dir(experiment, run_idx, runs_dir=runs_dir) / "summary.json").read_text())
    return summary["validation"][str(summary["best_checkpoint"])]["mean_return"]


def choose_setting(experiments: list[Experiment], *, runs_dir: Path) -> Experiment:
    """The experiment with the highest median validation return at the runs' chosen checkpoints.
    Ties go to the one listed first, so list experiments in tie-break order (for E1: smaller
    learning rate first, then smaller ε)."""
    medians = [
        float(np.median([validation_return_at_best(experiment, run_idx, runs_dir=runs_dir) for run_idx in range(experiment.n_runs)]))
        for experiment in experiments
    ]
    # np.argmax returns the first of equal values.
    return experiments[int(np.argmax(medians))]


def write_experiment_summary(experiment: Experiment, *, runs_dir: Path) -> Path:
    run_summaries = {
        run_idx: json.loads((run_dir(experiment, run_idx, runs_dir=runs_dir) / "summary.json").read_text())
        for run_idx in range(experiment.n_runs)
    }
    summary: dict = {
        "experiment": experiment.name,
        "n_runs": experiment.n_runs,
        "best_checkpoint": {str(run_idx): run["best_checkpoint"] for run_idx, run in run_summaries.items()},
        "validation_return_at_best": across_runs(
            [validation_return_at_best(experiment, run_idx, runs_dir=runs_dir) for run_idx in range(experiment.n_runs)]
        ),
        "learning_curves": _learning_curves(run_summaries),
    }

    if experiment.testbed.run_test:
        rooms = experiment.sound_environment.test_rooms
        summary["test"] = {
            room: {
                name: across_runs([run["test"][room][name] for run in run_summaries.values()])
                for name in SCALAR_METRICS
            } | {
                name: across_runs([run["test"][room]["front_back"][name] for run in run_summaries.values()])
                for name in FRONT_BACK_METRICS
            }
            for room in rooms
        }
        # Each run's metrics over every test room together, across runs.
        summary["test_all_rooms"] = {
            name: across_runs([run["test_all_rooms"][name] for run in run_summaries.values()]) for name in SCALAR_METRICS
        } | {
            name: across_runs([run["test_all_rooms"]["front_back"][name] for run in run_summaries.values()])
            for name in FRONT_BACK_METRICS
        }
        summary["failed_runs"] = [
            run_idx for run_idx, run in run_summaries.items()
            if any(run["test"][room]["timeout_rate"] > FAILED_TIMEOUT_RATE for room in rooms)
        ]

    path = runs_dir / experiment.name / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    return path


def _learning_curves(run_summaries: dict[int, dict]) -> dict[str, dict[str, list[float]]]:
    """Median and interquartile range across runs at each validation point."""
    checkpoints = sorted({int(n_trained) for run in run_summaries.values() for n_trained in run["validation"]})
    curves: dict[str, dict[str, list[float]]] = {"training_episodes": {"value": [float(n_trained) for n_trained in checkpoints]}}
    for name in LEARNING_CURVE_METRICS:
        values = np.array([
            [run["validation"][str(n_trained)][name] for n_trained in checkpoints] for run in run_summaries.values()
        ])
        curves[name] = {
            "median": np.median(values, axis=0).tolist(),
            "q25": np.quantile(values, 0.25, axis=0).tolist(),
            "q75": np.quantile(values, 0.75, axis=0).tolist(),
        }
    return curves
