"""Running whole experiments: every run of every experiment, spread over worker processes
(spec harness.md §5).

Runs are independent and each is seeded with its own index, so the results are the same whatever
the number of workers and whatever order runs finish in. A run whose folder already has summary.json
is finished and is skipped, so an interrupted experiment picks up where it stopped. A run that was
interrupted part-way is started again from scratch.
"""
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from soundloc.harness.experiment import Experiment
from soundloc.harness.stats import write_experiment_summary
from soundloc.harness.train import do_run, run_dir


def is_finished(experiment: Experiment, run_idx: int, *, runs_dir: Path) -> bool:
    return (run_dir(experiment, run_idx, runs_dir=runs_dir) / "summary.json").exists()


def do_experiments(experiments: list[Experiment], *, workers: int, runs_dir: Path) -> None:
    """Do every unfinished run of every experiment on `workers` processes, then write each
    experiment's summary. The laptop has 8 performance cores, so 8 workers suits it (D54)."""
    names = [experiment.name for experiment in experiments]
    if len(set(names)) != len(names):
        raise ValueError(f"experiment names must be unique, got {names}")

    to_do = [
        (experiment, run_idx) for experiment in experiments for run_idx in range(experiment.n_runs)
        if not is_finished(experiment, run_idx, runs_dir=runs_dir)
    ]
    for experiment, run_idx in to_do:
        # Left over from an interrupted run: start it again cleanly.
        shutil.rmtree(run_dir(experiment, run_idx, runs_dir=runs_dir), ignore_errors=True)

    n_runs = sum(experiment.n_runs for experiment in experiments)
    print(f"{n_runs - len(to_do)} of {n_runs} runs already finished; doing {len(to_do)} on {workers} workers")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(do_run, experiment, run_idx, runs_dir=runs_dir): (experiment.name, run_idx)
            for experiment, run_idx in to_do
        }
        for n_done, future in enumerate(as_completed(futures), start=1):
            name, run_idx = futures[future]
            future.result()  # raises here if the run failed
            print(f"[{n_done}/{len(to_do)}] {name} run {run_idx} done")

    for experiment in experiments:
        path = write_experiment_summary(experiment, runs_dir=runs_dir)
        print(f"Wrote {path}")
