"""Reading finished experiments, and writing the data behind each figure and table.

Everything here reads files the harness wrote (spec harness.md §2, §6): the experiment summary
and each run's summary. Every number in them comes from the harness's own compute_metrics and
across_runs, so the figures show exactly what the harness computed. Only F12 reads an evaluation
file, for its example episodes.
"""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from soundloc.harness.experiment import Experiment
from soundloc.harness.train import run_dir


@dataclass(frozen=True)
class ExperimentResults:
    experiment: Experiment
    # runs/<experiment>/summary.json, written by the harness (stats.write_experiment_summary).
    summary: dict
    # Each run's runs/<experiment>/run_NN/summary.json, in run order.
    run_summaries: list[dict]


def load_results(experiment: Experiment, *, runs_dir: Path) -> ExperimentResults:
    return ExperimentResults(
        experiment=experiment,
        summary=json.loads((runs_dir / experiment.name / "summary.json").read_text()),
        run_summaries=[
            json.loads((run_dir(experiment, run_idx, runs_dir=runs_dir) / "summary.json").read_text())
            for run_idx in range(experiment.n_runs)
        ],
    )


def values_by_run(result: ExperimentResults, metric: str) -> np.ndarray:
    """One value per run, over every test room together. Besides the harness's own metrics,
    "wrong_heading" is the share of episodes declared while not facing the source."""
    runs = [run["test_all_rooms"] for run in result.run_summaries]
    if metric == "wrong_heading":
        # Every episode is completed, declared at the wrong heading, or timed out.
        return np.array([1 - run["completion"] - run["timeout_rate"] for run in runs])
    return np.array([run[metric] for run in runs])


def room_label(table_id: str) -> str:
    """The short name the report uses: "ho1__white50__kemar" is HO1."""
    return table_id.split("__")[0].upper()


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    """The data behind a figure or table (spec analysis.md §1). Floats are written in full
    (repr), so the same results always give the same file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([[repr(value) if isinstance(value, float) else value for value in row] for row in rows])
