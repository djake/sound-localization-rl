"""AT32 (every figure and table builds) and AT33 (the numbers match the harness), on a small fake
experiment: two of E1's settings (the same starting learning rate, both values of ε) and deep Sarsa,
3 runs each, trained briefly in two rooms and tested in two others."""
import csv
import shutil
from dataclasses import replace

import numpy as np
import pytest

from soundloc.agents.deep_sarsa import DeepSarsaSpec
from soundloc.agents.sarsa import SarsaSpec
from soundloc.analysis.__main__ import build_all
from soundloc.analysis.results import load_results
from soundloc.experiments.e1 import E1, SOUND_ENVIRONMENT, TESTBED
from soundloc.experiments.e11 import E11
from soundloc.grid import N_DIRECTIONS
from soundloc.harness.experiment import Experiment
from soundloc.harness.experiments import do_experiments
from soundloc.harness.stats import across_runs, choose_setting
from soundloc.harness.train import run_dir
from soundloc.table import load_named_table

TRAINING_ROOMS = ("t1__white50__kemar", "t4__white50__kemar")
TEST_ROOMS = ("ho1__white50__kemar", "ho4__white50__kemar")
SMALL_TESTBED = replace(
    TESTBED, training_episodes=200, validate_every=100, validation_episodes=80,
    test_episodes_per_room=80, test_episodes_logged_step_by_step=40,
)
FIGURES = ("F2_ild_by_room", "F3_learning_curves", "F4_completion_by_direction", "F9_rooms",
           "F11_learning_rate_and_exploration", "F12_example_episodes", "F15_deep_sarsa", "F16_itd_and_bins")
TABLES = ("T1_settings", "T5_failed_runs", "T6_rooms", "T8_deep_sarsa")


def small_experiments():
    return [
        Experiment(
            name=f"small_{experiment.name}",
            agent=SarsaSpec(replace(experiment.agent.settings, decay_episodes=200)),
            sound_environment=replace(SOUND_ENVIRONMENT, training_rooms=TRAINING_ROOMS, test_rooms=TEST_ROOMS),
            testbed=SMALL_TESTBED,
            n_runs=3,
        )
        for experiment in E1[:2]
    ]


def small_deep_sarsa():
    settings = replace(E11[0].agent.settings, hidden_units=8, batch_size=16, buffer_size=500, learn_start=50, decay_episodes=200)
    return replace(small_experiments()[0], name="small_deep_sarsa", agent=DeepSarsaSpec(settings))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    experiments = small_experiments()
    runs_dir = tmp_path_factory.mktemp("runs")
    do_experiments([*experiments, small_deep_sarsa()], workers=4, runs_dir=runs_dir)
    out = tmp_path_factory.mktemp("out")
    build_all(experiments, small_deep_sarsa(), runs_dir=runs_dir, figures_dir=out / "figures", tables_dir=out / "tables")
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
    build_all(experiments, small_deep_sarsa(), runs_dir=runs_dir, figures_dir=tmp_path / "figures", tables_dir=tmp_path / "tables")
    for first in sorted(out.rglob("*")):
        if first.is_file():
            assert first.read_bytes() == (tmp_path / first.relative_to(out)).read_bytes(), first.name


# AT33: the numbers match the harness

def test_at33_f3_and_f9_are_the_experiment_summaries(built):
    experiments, runs_dir, out = built
    summaries = {experiment.name: load_results(experiment, runs_dir=runs_dir).summary for experiment in [*experiments, small_deep_sarsa()]}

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
        runs = [run["test_all_rooms"] for run in results[row["experiment"]].run_summaries]
        if row["metric"] == "wrong_heading":
            run_values = [1 - run["completion"] - run["timeout_rate"] for run in runs]
        else:
            run_values = [run[row["metric"]] for run in runs]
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


def test_at33_t8_and_f15_follow_from_the_run_summaries(built):
    experiments, runs_dir, out = built
    tabular = load_results(choose_setting(experiments, runs_dir=runs_dir), runs_dir=runs_dir)
    deep = load_results(small_deep_sarsa(), runs_dir=runs_dir)

    for row in read_csv(out / "tables" / "T8_deep_sarsa_paired.csv"):
        if row["metric"] == "completion":
            pairs = [(a["test_all_rooms"]["completion"], b["test_all_rooms"]["completion"])
                     for a, b in zip(tabular.run_summaries, deep.run_summaries)]
            assert float(row["mean_difference"]) == pytest.approx(sum(b - a for a, b in pairs) / 3, abs=1e-12)
            assert int(row["n_runs_higher"]) == sum(b > a for a, b in pairs)

    by_name = {result.experiment.name: result for result in (tabular, deep)}
    f15 = read_csv(out / "figures" / "F15_deep_sarsa.csv")
    assert {row["experiment"] for row in f15} == set(by_name)
    for row in f15:
        completions = [run["validation"][row["training_episodes"]]["completion"] for run in by_name[row["experiment"]].run_summaries]
        assert float(row["share_of_runs_below_90"]) == pytest.approx(sum(value < 0.9 for value in completions) / 3)
        assert float(row["completion_median"]) == pytest.approx(sorted(completions)[1], abs=1e-12)


def test_at33_all_rooms_test_metrics_weight_every_episode_equally(built):
    """Every test episode counts once, so with the same number of episodes in each room, completion
    over every room together is the mean of the rooms' completions."""
    experiments, runs_dir, _ = built
    result = load_results(experiments[0], runs_dir=runs_dir)
    for run_summary in result.run_summaries:
        by_room = [run_summary["test"][room]["completion"] for room in TEST_ROOMS]
        assert run_summary["test_all_rooms"]["completion"] == pytest.approx(sum(by_room) / len(by_room), abs=1e-12)
        assert run_summary["test_all_rooms"]["n_episodes"] == SMALL_TESTBED.test_episodes_per_room * len(TEST_ROOMS)


def test_the_analysis_needs_only_the_summaries_and_the_f12_file(built, tmp_path):
    """Everything but F12 builds from the summaries, so the committed subset of runs/ is enough."""
    experiments, runs_dir, _ = built
    copy = tmp_path / "runs"
    shutil.copytree(runs_dir, copy)
    shown = choose_setting(experiments, runs_dir=copy)
    keep = run_dir(shown, 0, runs_dir=copy) / "eval" / f"test__{TEST_ROOMS[0]}.npz"
    for path in copy.rglob("*.npz"):
        if path != keep and not path.name.startswith("policy_"):
            path.unlink()
    build_all(experiments, small_deep_sarsa(), runs_dir=copy, figures_dir=tmp_path / "figures", tables_dir=tmp_path / "tables")


def test_f16_is_the_room_tables_mean_itd(built):
    """F16's curve is each room's ITD averaged over every heading and stored reading, then over rooms."""
    _, _, out = built
    rows = {float(row["relative_deg"]): row for row in read_csv(out / "figures" / "F16_itd_and_bins.csv")}
    assert len(rows) == N_DIRECTIONS
    for room in TRAINING_ROOMS:
        itd_us = load_named_table(room).itd_us
        expected = np.mean([itd_us[heading, (heading + 3) % N_DIRECTIONS, :] for heading in range(N_DIRECTIONS)])
        assert float(rows[27.0][f"itd_{room}_us"]) == pytest.approx(float(expected), abs=1e-4)
    assert float(rows[27.0]["itd_mean_us"]) == pytest.approx(
        np.mean([float(rows[27.0][f"itd_{room}_us"]) for room in TRAINING_ROOMS]), abs=1e-4)
