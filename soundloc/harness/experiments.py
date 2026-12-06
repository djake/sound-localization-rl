"""Running whole experiments: every seed of every experiment, spread over worker processes
(spec harness.md §5).

Runs are independent and each is seeded by its own seed, so the results are the same whatever the
number of workers and whatever order runs finish in. A run whose folder already has summary.json
is finished and is skipped, so an interrupted experiment picks up where it stopped. A run that was
interrupted part-way is started again from scratch.
"""
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from soundloc.harness.experiment import Experiment
from soundloc.harness.stats import write_experiment_summary
from soundloc.harness.train import RUNS_DIR, do_run, run_dir

# The laptop has 8 performance cores (D54).
DEFAULT_WORKERS = 8


def is_finished(experiment: Experiment, seed: int, runs_dir: Path = RUNS_DIR) -> bool:
    return (run_dir(experiment, seed, runs_dir) / "summary.json").exists()


def do_experiments(experiments: list[Experiment], *, workers: int = DEFAULT_WORKERS, runs_dir: Path = RUNS_DIR) -> None:
    """Do every unfinished run of every experiment, then write each experiment's summary."""
    names = [experiment.name for experiment in experiments]
    if len(set(names)) != len(names):
        raise ValueError(f"experiment names must be unique, got {names}")

    to_do = [
        (experiment, seed) for experiment in experiments for seed in experiment.seeds
        if not is_finished(experiment, seed, runs_dir)
    ]
    for experiment, seed in to_do:
        # Left over from an interrupted run: start it again cleanly.
        shutil.rmtree(run_dir(experiment, seed, runs_dir), ignore_errors=True)

    n_runs = sum(len(experiment.seeds) for experiment in experiments)
    print(f"{n_runs - len(to_do)} of {n_runs} runs already finished; doing {len(to_do)} on {workers} workers")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(do_run, experiment, seed, runs_dir): (experiment.name, seed) for experiment, seed in to_do}
        for n_done, future in enumerate(as_completed(futures), start=1):
            name, seed = futures[future]
            future.result()  # raises here if the run failed
            print(f"[{n_done}/{len(to_do)}] {name} seed {seed} done")

    for experiment in experiments:
        path = write_experiment_summary(experiment, runs_dir)
        print(f"Wrote {path}")
