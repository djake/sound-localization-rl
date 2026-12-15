"""Build every figure and table for the report from E1's and E6's finished runs (spec
analysis.md).

    uv run python -m soundloc.analysis

Run soundloc.experiments.e1 and soundloc.experiments.e6 first. Figures go to report/figures and
tables to report/tables, each with the CSV of the data it shows. Nothing is trained or scored
again: this only reads the files the harness wrote, and the room tables.
"""
from pathlib import Path

from soundloc.analysis import figures, finer_bins, tables
from soundloc.analysis.results import load_results
from soundloc.experiments.e1 import E1
from soundloc.experiments.e6 import E6
from soundloc.harness.experiment import Experiment
from soundloc.harness.stats import choose_setting
from soundloc.harness.train import RUNS_DIR

REPORT_DIR = Path(__file__).resolve().parents[2] / "report"
# The room without echoes, shown with the others for reference in F2.
ECHO_FREE_ROOM = "echofree__white50__kemar"


def build_all(experiments: list[Experiment], *, runs_dir: Path, figures_dir: Path, tables_dir: Path) -> None:
    results = [load_results(experiment, runs_dir=runs_dir) for experiment in experiments]
    # The setting F4 and F12 show alone, chosen by the harness on validation (harness.md §5).
    shown_name = choose_setting(experiments, runs_dir=runs_dir).name
    shown = next(result for result in results if result.experiment.name == shown_name)
    rooms = experiments[0].sound_environment.test_rooms

    figures.f2_ild_by_room(rooms, ECHO_FREE_ROOM, figures_dir)
    figures.f3_learning_curves(results, figures_dir)
    figures.f4_completion_by_direction(shown, figures_dir)
    figures.f9_rooms(results, figures_dir)
    figures.f11_learning_rate_and_exploration(results, figures_dir)
    figures.f12_example_episodes(shown, runs_dir=runs_dir, out_dir=figures_dir)
    tables.t1_settings(results, tables_dir)
    tables.t5_failed_runs(results, tables_dir)
    tables.t6_rooms(rooms, tables_dir)


def build_finer_bins(experiments: dict[str, Experiment], *, runs_dir: Path, figures_dir: Path, tables_dir: Path) -> None:
    """experiments maps each agent's bins, as shown, to its experiment."""
    results = {name: load_results(experiment, runs_dir=runs_dir) for name, experiment in experiments.items()}
    finer_bins.f14_finer_bins(results, figures_dir)
    finer_bins.t7_finer_bins(results, tables_dir)


def main() -> None:
    figures_dir, tables_dir = REPORT_DIR / "figures", REPORT_DIR / "tables"
    build_all(E1, runs_dir=RUNS_DIR, figures_dir=figures_dir, tables_dir=tables_dir)
    # ITD / ILD bins at the current heading.
    experiments = {
        "5 / 3 (E1)": E1[0],
        "5 / 3, evenly spaced": E6[2],
        "9 / 5, E1's edges and more": E6[0],
        "9 / 5, evenly spaced": E6[1],
    }
    build_finer_bins(experiments, runs_dir=RUNS_DIR, figures_dir=figures_dir, tables_dir=tables_dir)
    print(f"Wrote figures to {REPORT_DIR / 'figures'} and tables to {REPORT_DIR / 'tables'}")


if __name__ == "__main__":
    main()
