"""AT32 (every figure and table builds) and AT33 (the numbers match the harness), on a small fake
experiment: two of E1's settings (the same starting learning rate, both values of ε), 3 runs each,
trained briefly in two rooms."""
import csv
import shutil
from dataclasses import replace

import pytest

from soundloc.agents.sarsa import SarsaSpec
from soundloc.analysis.__main__ import build_all, build_state_size
from soundloc.analysis.results import load_results
from soundloc.experiments.e1 import E1, SOUND_ENVIRONMENT, TESTBED
from soundloc.harness.experiment import Experiment
from soundloc.harness.experiments import do_experiments
from soundloc.harness.stats import across_runs, choose_setting
from soundloc.harness.train import run_dir

ROOMS = ("t1__white50__kemar", "t4__white50__kemar")
SMALL_TESTBED = replace(
    TESTBED, training_episodes=200, validate_every=100, validation_episodes=80,
    test_episodes_per_room=80, test_episodes_logged_step_by_step=40,
)
FIGURES = ("F2_ild_by_room", "F3_learning_curves", "F4_completion_by_direction", "F9_rooms",
           "F11_learning_rate_and_exploration", "F12_example_episodes")
TABLES = ("T1_settings", "T5_failed_runs", "T6_rooms")


def small_experiments():
    return [
        Experiment(
            name=f"small_{experiment.name}",
            agent=SarsaSpec(replace(experiment.agent.settings, decay_episodes=200)),
            sound_environment=replace(SOUND_ENVIRONMENT, training_rooms=ROOMS, test_rooms=ROOMS),
            testbed=SMALL_TESTBED,
            n_runs=3,
        )
        for experiment in E1[:2]
    ]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    experiments = small_experiments()
    runs_dir = tmp_path_factory.mktemp("runs")
    do_experiments(experiments, workers=4, runs_dir=runs_dir)
    out = tmp_path_factory.mktemp("out")
    build_all(experiments, runs_dir=runs_dir, figures_dir=out / "figures", tables_dir=out / "tables")
    return experiments, runs_dir, out


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


# AT32: every figure and table builds

def test_at32_every_figure_and_table_is_written_with_its_data(built):
    _, _, out = built
    for name in FIGURES:
        for suffix in ("pdf", "png", "csv"):
            assert (out / "figures" / f"{name}.{suffix}").stat().st_size > 0, (name, suffix)
    for name in TABLES:
        for suffix in ("csv", "tex"):
            assert (out / "tables" / f"{name}.{suffix}").stat().st_size > 0, (name, suffix)


def test_at32_a_second_build_gives_identical_files(built, tmp_path):
    experiments, runs_dir, out = built
    build_all(experiments, runs_dir=runs_dir, figures_dir=tmp_path / "figures", tables_dir=tmp_path / "tables")
    for first in sorted(out.rglob("*")):
        if first.is_file():
            assert first.read_bytes() == (tmp_path / first.relative_to(out)).read_bytes(), first.name


# AT33: the numbers match the harness

def test_at33_f3_and_f9_are_the_experiment_summaries(built):
    experiments, runs_dir, out = built
    summaries = {experiment.name: load_results(experiment, runs_dir=runs_dir).summary for experiment in experiments}

    for row in read_csv(out / "figures" / "F3_learning_curves.csv"):
        curves = summaries[row["experiment"]]["learning_curves"]
        i = curves["training_episodes"]["value"].index(float(row["training_episodes"]))
        for metric in ("completion", "actions_relative_to_oracle"):
            for key in ("median", "q25", "q75"):
                assert float(row[f"{metric}_{key}"]) == pytest.approx(curves[metric][key][i], abs=1e-9)

    for row in read_csv(out / "figures" / "F9_rooms.csv"):
        expected = summaries[row["experiment"]]["test"][row["room"]][row["metric"]]
        for key in ("median", "min", "max"):
            assert float(row[key]) == pytest.approx(expected[key], abs=1e-9)


def test_at33_t1_and_f11_are_the_all_rooms_test_summaries(built):
    experiments, runs_dir, out = built
    results = {experiment.name: load_results(experiment, runs_dir=runs_dir) for experiment in experiments}

    t1 = read_csv(out / "tables" / "T1_settings.csv")
    for row in t1:
        if row["experiment"] == "oracle":
            continue
        run_values = [run["test_all_rooms"][row["metric"]] for run in results[row["experiment"]].run_summaries]
        expected = across_runs(run_values)
        for key in ("median", "min", "max"):
            assert float(row[key]) == pytest.approx(expected[key], abs=1e-9)
    assert {row["experiment"] for row in t1} == {*results, "oracle"}

    by_setting = {
        (result.experiment.agent.settings.alpha_start, result.experiment.agent.settings.epsilon_start): result
        for result in results.values()
    }
    for row in read_csv(out / "figures" / "F11_learning_rate_and_exploration.csv"):
        result = by_setting[(float(row["alpha_start"]), float(row["epsilon_start"]))]
        expected = across_runs([run["test_all_rooms"][row["metric"]] for run in result.run_summaries])["median"]
        assert float(row["median"]) == pytest.approx(expected, abs=1e-9)


def test_at33_all_rooms_test_metrics_weight_every_episode_equally(built):
    """Every test episode counts once, so with the same number of episodes in each room, completion
    over every room together is the mean of the rooms' completions."""
    experiments, runs_dir, _ = built
    result = load_results(experiments[0], runs_dir=runs_dir)
    for run_summary in result.run_summaries:
        by_room = [run_summary["test"][room]["completion"] for room in ROOMS]
        assert run_summary["test_all_rooms"]["completion"] == pytest.approx(sum(by_room) / len(by_room), abs=1e-12)
        assert run_summary["test_all_rooms"]["n_episodes"] == SMALL_TESTBED.test_episodes_per_room * len(ROOMS)


def test_the_analysis_needs_only_the_summaries_and_the_f12_file(built, tmp_path):
    """Everything but F12 builds from the summaries, so the committed subset of runs/ is enough."""
    experiments, runs_dir, _ = built
    copy = tmp_path / "runs"
    shutil.copytree(runs_dir, copy)
    shown = choose_setting(experiments, runs_dir=copy)
    keep = run_dir(shown, 0, runs_dir=copy) / "eval" / f"test__{ROOMS[0]}.npz"
    for path in copy.rglob("*.npz"):
        if path != keep and not path.name.startswith("policy_"):
            path.unlink()
    build_all(experiments, runs_dir=copy, figures_dir=tmp_path / "figures", tables_dir=tmp_path / "tables")


def test_at33_t7_is_the_test_summaries_and_their_paired_differences(built, tmp_path):
    experiments, runs_dir, _ = built
    first, second = experiments
    for out in ("one", "two"):
        build_state_size({"small": first, "large": second}, runs_dir=runs_dir, figures_dir=tmp_path / out, tables_dir=tmp_path / out)
    for path in sorted((tmp_path / "one").iterdir()):
        assert path.read_bytes() == (tmp_path / "two" / path.name).read_bytes(), path.name

    runs = {e.name: [run["test_all_rooms"] for run in load_results(e, runs_dir=runs_dir).run_summaries] for e in experiments}
    medians = {(row["experiment"], row["metric"]): float(row["median"]) for row in read_csv(tmp_path / "one" / "T7_state_size.csv")}
    for name, summaries in runs.items():
        assert medians[name, "completion"] == pytest.approx(across_runs([run["completion"] for run in summaries])["median"], abs=1e-9)
    for row in read_csv(tmp_path / "one" / "T7_state_size_paired.csv"):
        assert row["experiment"] == second.name
        if row["metric"] != "wrong_heading":
            differences = [b[row["metric"]] - a[row["metric"]] for a, b in zip(runs[first.name], runs[second.name])]
            assert float(row["mean_difference"]) == pytest.approx(across_runs(differences)["mean"], abs=1e-9)
