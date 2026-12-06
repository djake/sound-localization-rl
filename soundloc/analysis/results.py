"""Reading finished experiments, and writing the data behind each figure and table.

Everything here reads files the harness wrote (spec harness.md §2, §6): the experiment summary,
each run's summary, and its test files. Metrics come from the harness's own compute_metrics and
across_runs, so every number in a figure is the number the harness would give.
"""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from soundloc.harness.experiment import Experiment
from soundloc.harness.metrics import Evaluation, Metrics, compute_metrics, load_evaluation, pool_evaluations
from soundloc.harness.train import run_dir


@dataclass(frozen=True)
class ExperimentResults:
    experiment: Experiment
    # runs/<experiment>/summary.json, written by the harness (stats.write_experiment_summary).
    summary: dict
    # Each run's runs/<experiment>/run_NN/summary.json, in run order.
    run_summaries: list[dict]
    # Each run's metrics over its test files for every room together, in run order.
    pooled_test: list[Metrics]
    # The oracle's mean return on those same episodes. Every run is tested on the same episodes,
    # so it is the same for every run.
    oracle_mean_return: float


def load_results(experiment: Experiment, *, runs_dir: Path) -> ExperimentResults:
    run_folders = [run_dir(experiment, run_idx, runs_dir=runs_dir) for run_idx in range(experiment.n_runs)]
    pooled = [pooled_test_evaluation(experiment, folder) for folder in run_folders]
    oracle_mean_returns = {float(np.mean(evaluation["oracle_return"])) for evaluation in pooled}
    if len(oracle_mean_returns) != 1:
        raise ValueError(f"{experiment.name}: the runs were not tested on the same episodes")
    return ExperimentResults(
        experiment=experiment,
        summary=json.loads((runs_dir / experiment.name / "summary.json").read_text()),
        run_summaries=[json.loads((folder / "summary.json").read_text()) for folder in run_folders],
        pooled_test=[compute_metrics(evaluation) for evaluation in pooled],
        oracle_mean_return=oracle_mean_returns.pop(),
    )


def pooled_test_evaluation(experiment: Experiment, folder: Path) -> Evaluation:
    """One run's test episodes in every test room, as one evaluation."""
    return pool_evaluations([
        load_evaluation(folder / "eval" / f"test__{room}.npz") for room in experiment.sound_environment.test_rooms
    ])


def room_label(table_id: str) -> str:
    """The short name the report uses: "t1__white50__kemar" is T1."""
    return table_id.split("__")[0].upper()


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    """The data behind a figure or table (spec analysis.md §1). Floats are written in full
    (repr), so the same results always give the same file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([[repr(value) if isinstance(value, float) else value for value in row] for row in rows])
