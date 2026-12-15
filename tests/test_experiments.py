"""AT27 items 2 and 3 (experiments are repeatable and resumable), AT30 (choices never read test
results), and the statistics across runs."""
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from soundloc.agents.sarsa import SarsaSpec
from soundloc.experiments.e1 import E1, SOUND_ENVIRONMENT, TESTBED
from soundloc.experiments.e6 import E6
from soundloc.experiments.e7 import E7
from soundloc.experiments.e8 import E8
from soundloc.experiments.e10 import E10
from soundloc.experiments.e11 import E11
from soundloc.experiments.e12 import E12
from soundloc.experiments.e13 import E13
from soundloc.experiments.unseen_rooms import AGENTS, UNSEEN_ROOMS, score_in_unseen_rooms
from soundloc.harness.experiment import Experiment
from soundloc.harness.experiments import do_experiments
from soundloc.harness.final_test import score_final_policies, score_policy
from soundloc.harness.stats import across_runs, choose_setting
from soundloc.harness.train import run_dir

ROOM = ("t1__white50__kemar",)
TINY_TESTBED = replace(
    TESTBED, training_episodes=500, validate_every=250, validation_episodes=80,
    test_episodes_per_room=80, test_episodes_logged_step_by_step=40,
)


def tiny(name, n_runs=4, alpha=0.01):
    return Experiment(
        name=name,
        agent=SarsaSpec(replace(E1[0].agent.settings, alpha_start=alpha)),
        sound_environment=replace(SOUND_ENVIRONMENT, training_rooms=ROOM, test_rooms=ROOM),
        testbed=TINY_TESTBED,
        n_runs=n_runs,
    )


def npz_contents(path):
    with np.load(path) as contents:
        return {name: contents[name] for name in contents.files}


# AT27 item 2: the number of workers changes nothing

def test_at27_one_worker_and_three_give_the_same_results(tmp_path):
    do_experiments([tiny("same")], workers=1, runs_dir=tmp_path / "one")
    do_experiments([tiny("same")], workers=3, runs_dir=tmp_path / "three")

    one, three = tmp_path / "one" / "same", tmp_path / "three" / "same"
    assert (one / "summary.json").read_text() == (three / "summary.json").read_text()
    for path in sorted(one.rglob("*.npz")):
        first, second = npz_contents(path), npz_contents(three / path.relative_to(one))
        for name in first:
            assert np.array_equal(first[name], second[name], equal_nan=first[name].dtype.kind == "f"), (path, name)


# AT27 item 3: an interrupted experiment resumes

def test_at27_restarting_finishes_the_missing_runs_and_leaves_the_rest(tmp_path):
    do_experiments([tiny("resumed", n_runs=2)], workers=2, runs_dir=tmp_path)
    finished = {
        run_idx: (run_dir(tiny("resumed"), run_idx, runs_dir=tmp_path) / "summary.json").stat().st_mtime_ns for run_idx in (0, 1)
    }

    # Run 2 was interrupted part-way: its folder exists but has no summary.
    interrupted = run_dir(tiny("resumed"), 2, runs_dir=tmp_path)
    interrupted.mkdir(parents=True)
    (interrupted / "half_written.npz").write_bytes(b"")

    do_experiments([tiny("resumed")], workers=2, runs_dir=tmp_path)
    for run_idx in (0, 1):
        assert (run_dir(tiny("resumed"), run_idx, runs_dir=tmp_path) / "summary.json").stat().st_mtime_ns == finished[run_idx]
    for run_idx in (2, 3):
        assert (run_dir(tiny("resumed"), run_idx, runs_dir=tmp_path) / "summary.json").exists()
    assert not (interrupted / "half_written.npz").exists()
    summary = json.loads((tmp_path / "resumed" / "summary.json").read_text())
    assert summary["n_runs"] == 4


# AT30: choices never read test results

def test_at30_choices_ignore_test_files(tmp_path):
    experiments = [tiny("slow_learner", n_runs=2), tiny("fast_learner", n_runs=2, alpha=0.5)]
    do_experiments(experiments, workers=2, runs_dir=tmp_path)
    chosen = choose_setting(experiments, runs_dir=tmp_path)
    best_checkpoints = [json.loads((run_dir(e, s, runs_dir=tmp_path) / "summary.json").read_text())["best_checkpoint"]
                        for e in experiments for s in range(e.n_runs)]

    for path in tmp_path.rglob("test__*.npz"):
        path.unlink()
    assert choose_setting(experiments, runs_dir=tmp_path) == chosen
    assert best_checkpoints == [json.loads((run_dir(e, s, runs_dir=tmp_path) / "summary.json").read_text())["best_checkpoint"]
                                for e in experiments for s in range(e.n_runs)]


def test_at30_tied_settings_go_to_the_one_listed_first(tmp_path):
    # Two experiments with identical settings give identical results: a tie.
    first, second = tiny("first", n_runs=1), tiny("second", n_runs=1)
    do_experiments([first, second], workers=2, runs_dir=tmp_path)
    assert choose_setting([first, second], runs_dir=tmp_path) == first
    assert choose_setting([second, first], runs_dir=tmp_path) == second


def test_e1_is_listed_in_tie_break_order():
    settings = [(e.agent.settings.alpha_start, e.agent.settings.epsilon_start) for e in E1]
    assert settings == [(0.01, 0.1), (0.01, 0.3), (0.1, 0.1), (0.1, 0.3)]
    assert all(e.n_runs == 30 for e in E1)


def test_e1_settings_differ_only_in_alpha_and_epsilon():
    for e1_experiment in E1:
        assert e1_experiment.sound_environment == SOUND_ENVIRONMENT
        assert e1_experiment.testbed == TESTBED
        assert replace(e1_experiment.agent.settings, alpha_start=0.01, epsilon_start=0.1) == E1[0].agent.settings


def test_e6_differs_from_e1_only_in_the_current_headings_edges():
    """Every setting is E1's first with other edges (D63)."""
    e1_experiment = E1[0]
    e1_settings = e1_experiment.agent.settings
    for e6_experiment in E6:
        e6_settings = e6_experiment.agent.settings
        assert replace(e6_settings, itd_bin_edges_us=e1_settings.itd_bin_edges_us, ild_bin_edges_db=e1_settings.ild_bin_edges_db) == e1_settings
        assert replace(e6_experiment, name=e1_experiment.name, agent=e1_experiment.agent) == e1_experiment

    # (ITD edges, ILD edges): 9 and 5 bins twice, then as many as E1.
    n_edges = [(len(e.agent.settings.itd_bin_edges_us), len(e.agent.settings.ild_bin_edges_db)) for e in E6]
    assert n_edges == [(4, 2), (4, 2), (2, 1)]
    # The first keeps E1's edges.
    assert set(e1_settings.itd_bin_edges_us) < set(E6[0].agent.settings.itd_bin_edges_us)
    assert set(e1_settings.ild_bin_edges_db) < set(E6[0].agent.settings.ild_bin_edges_db)


def test_e7_is_e6s_evenly_spaced_settings_trained_longer():
    e6_by_name = {e6_experiment.name: e6_experiment for e6_experiment in E6}
    assert [e.name for e in E7] == ["E7_even_bins", "E7_finer_even_bins"]
    for e7_experiment in E7:
        e6_experiment = e6_by_name[e7_experiment.name.replace("E7_", "E6_")]
        assert e7_experiment.testbed.training_episodes == 1_200_000
        shortened = replace(e7_experiment.testbed, training_episodes=e6_experiment.testbed.training_episodes)
        assert replace(e7_experiment, name=e6_experiment.name, testbed=shortened) == e6_experiment


def test_e8_differs_from_e6_even_bins_only_in_partial_credit():
    (e8_experiment,) = E8
    (e6_experiment,) = [e for e in E6 if e.name == "E6_even_bins"]
    e8_settings = e8_experiment.sound_environment.settings
    assert not e8_settings.partial_credit
    with_partial_credit = replace(e8_experiment.sound_environment, settings=replace(e8_settings, partial_credit=True))
    assert replace(e8_experiment, name=e6_experiment.name, sound_environment=with_partial_credit) == e6_experiment


def test_scoring_a_saved_policy_gives_what_the_run_measured(tmp_path):
    experiment = tiny("final", n_runs=2)
    do_experiments([experiment], workers=1, runs_dir=tmp_path)
    for run_idx in range(2):
        folder = run_dir(experiment, run_idx, runs_dir=tmp_path)
        summary = json.loads((folder / "summary.json").read_text())
        best = score_policy(experiment, run_idx, policy="policy_best.npz", rooms=ROOM, runs_dir=tmp_path)
        assert json.dumps(best) == json.dumps({"test": summary["test"], "test_all_rooms": summary["test_all_rooms"]})

    score_final_policies([experiment], workers=1, runs_dir=tmp_path)
    across = json.loads((tmp_path / "final" / "final_test.json").read_text())
    each = [json.loads((run_dir(experiment, i, runs_dir=tmp_path) / "final_test.json").read_text()) for i in range(2)]
    assert across["test_all_rooms"]["completion"]["mean"] == pytest.approx(np.mean([run["test_all_rooms"]["completion"] for run in each]))


def test_unseen_rooms_are_rooms_no_agent_trained_in():
    assert len(UNSEEN_ROOMS) == 4
    for experiment in AGENTS:
        assert not set(UNSEEN_ROOMS) & set(experiment.sound_environment.training_rooms)


def test_scoring_in_unseen_rooms(tmp_path):
    experiment = tiny("unseen", n_runs=2)
    do_experiments([experiment], workers=1, runs_dir=tmp_path)
    score_in_unseen_rooms([experiment], workers=1, runs_dir=tmp_path)
    across = json.loads((tmp_path / "unseen" / "unseen_rooms.json").read_text())
    for policy in ("policy_best", "policy_final"):
        assert set(across[policy]["test"]) == set(UNSEEN_ROOMS)
        each_room = [across[policy]["test"][room]["completion"]["mean"] for room in UNSEEN_ROOMS]
        assert across[policy]["test_all_rooms"]["completion"]["mean"] == pytest.approx(np.mean(each_room))


def test_e11_is_e10s_chosen_setting_tested_as_e8_is():
    (e8_experiment,), (e11_experiment,) = E8, E11
    assert e11_experiment.agent == E10[2].agent
    assert replace(e11_experiment, name=e8_experiment.name, agent=e8_experiment.agent) == e8_experiment


def test_e12_completes_the_comparison_of_bins_and_reward():
    (e8_experiment,), (e12_experiment,) = E8, E12
    assert e12_experiment.agent == E1[0].agent
    assert e12_experiment.sound_environment == e8_experiment.sound_environment
    assert (e12_experiment.testbed, e12_experiment.n_runs) == (E1[0].testbed, E1[0].n_runs)


def test_e13_differs_from_e11_only_in_the_final_learning_rate():
    (e11_experiment,), (e13_experiment,) = E11, E13
    assert e13_experiment.agent.settings == replace(e11_experiment.agent.settings, learning_rate_end_factor=0.01)
    assert e13_experiment.sound_environment == e11_experiment.sound_environment
    assert replace(e13_experiment.testbed, run_test=True) == e11_experiment.testbed


# Statistics across runs

def test_across_runs():
    summary = across_runs([1.0, 2.0, 3.0, 4.0])
    assert (summary["n_runs"], summary["median"], summary["min"], summary["max"], summary["mean"]) == (4, 2.5, 1.0, 4.0, 2.5)
    # t(0.975, 3) = 3.18245; standard deviation 1.29099; half-width 3.18245 · 1.29099 / 2.
    assert summary["ci95_low"] == pytest.approx(2.5 - 3.182446 * 1.290994 / 2, abs=1e-5)
    assert summary["ci95_high"] == pytest.approx(2.5 + 3.182446 * 1.290994 / 2, abs=1e-5)
    assert math.isnan(across_runs([1.0])["ci95_low"])


def test_experiment_summary_has_learning_curves_and_test_results(tmp_path):
    do_experiments([tiny("summarized", n_runs=2)], workers=2, runs_dir=tmp_path)
    summary = json.loads((tmp_path / "summarized" / "summary.json").read_text())
    assert summary["learning_curves"]["training_episodes"]["value"] == [0.0, 250.0, 500.0]
    assert len(summary["learning_curves"]["completion"]["median"]) == 3
    assert summary["test"][ROOM[0]]["completion"]["n_runs"] == 2
    assert "failed_runs" in summary
