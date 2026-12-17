"""Build every figure and table for the report from the finished runs of E1 and E11 (spec
analysis.md).

    uv run python -m soundloc.analysis

Run soundloc.experiments.e1 and soundloc.experiments.e11 first. Figures go to report/figures and tables to report/tables, each
with the CSV of the data it shows. Nothing is trained or scored again: this only reads the files
the harness wrote, and the room tables.
"""
from pathlib import Path

from soundloc.analysis import deep_sarsa, figures, tables
from soundloc.analysis.results import load_results
from soundloc.experiments.e1 import E1
from soundloc.experiments.e11 import E11
from soundloc.harness.experiment import Experiment
from soundloc.harness.stats import choose_setting
from soundloc.harness.train import RUNS_DIR

REPORT_DIR = Path(__file__).resolve().parents[2] / "report"
# The room without echoes, shown with the others for reference in F2.
ECHO_FREE_ROOM = "echofree__white50__kemar"


def build_all(
    experiments: list[Experiment], deep_sarsa_experiment: Experiment, *, runs_dir: Path, figures_dir: Path, tables_dir: Path,
) -> None:
    """experiments are E1's settings. deep_sarsa_experiment is compared with the one shown alone."""
    results = [load_results(experiment, runs_dir=runs_dir) for experiment in experiments]
    deep_sarsa_result = load_results(deep_sarsa_experiment, runs_dir=runs_dir)
    # The setting F4, F12, F15 and T8 show alone, chosen by the harness on validation (harness.md §5).
    shown_name = choose_setting(experiments, runs_dir=runs_dir).name
    shown = next(result for result in results if result.experiment.name == shown_name)
    sound_environment = experiments[0].sound_environment
    training_rooms, test_rooms = sound_environment.training_rooms, sound_environment.test_rooms

    figures.f2_ild_by_room(training_rooms=training_rooms, test_rooms=test_rooms, echo_free_id=ECHO_FREE_ROOM, out_dir=figures_dir)
    figures.f3_learning_curves(results, figures_dir)
    figures.f4_completion_by_direction(shown, figures_dir)
    figures.f9_rooms([*results, deep_sarsa_result], figures_dir)
    figures.f11_learning_rate_and_exploration(results, figures_dir)
    figures.f12_example_episodes(shown, runs_dir=runs_dir, out_dir=figures_dir)
    # Every E1 setting has the same bins.
    center_edge_us, far_edge_us = experiments[0].agent.settings.itd_bin_edges_us
    figures.f16_itd_and_bins(training_rooms, center_edge_us=center_edge_us, far_edge_us=far_edge_us,
                             sigma_us=sound_environment.settings.sigma_us, out_dir=figures_dir)
    tables.t1_settings(results, tables_dir)
    tables.t5_failed_runs(results, tables_dir)
    tables.t6_rooms(training_rooms=training_rooms, test_rooms=test_rooms, out_dir=tables_dir)
    deep_sarsa.f15_deep_sarsa(shown, deep_sarsa_result, figures_dir)
    deep_sarsa.t8_deep_sarsa(shown, deep_sarsa_result, tables_dir)


def main() -> None:
    [deep_sarsa_experiment] = E11
    build_all(E1, deep_sarsa_experiment, runs_dir=RUNS_DIR, figures_dir=REPORT_DIR / "figures", tables_dir=REPORT_DIR / "tables")
    print(f"Wrote figures to {REPORT_DIR / 'figures'} and tables to {REPORT_DIR / 'tables'}")


if __name__ == "__main__":
    main()
