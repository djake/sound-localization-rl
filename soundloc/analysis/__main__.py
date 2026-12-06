"""Build every figure and table for the report from E1's finished runs (spec analysis.md).

    uv run python -m soundloc.analysis

Run soundloc.experiments.e1 first. Figures go to report/figures and tables to report/tables, each
with the CSV of the data it shows. Nothing is trained or scored again: this only reads the files
the harness wrote, and the room tables.
"""
from pathlib import Path

from soundloc.analysis import figures, tables
from soundloc.analysis.results import load_results
from soundloc.experiments.e1 import E1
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


def main() -> None:
    build_all(E1, runs_dir=RUNS_DIR, figures_dir=REPORT_DIR / "figures", tables_dir=REPORT_DIR / "tables")
    print(f"Wrote figures to {REPORT_DIR / 'figures'} and tables to {REPORT_DIR / 'tables'}")


if __name__ == "__main__":
    main()
