"""AT27 item 1 (a run is repeatable), AT28 (evaluation logs are complete and consistent), and
AT29 on a real file, from a short run in two of the real training rooms."""
import json

import numpy as np
import pytest

from soundloc.agents.sarsa import SarsaSpec
from soundloc.environment import Action, Split
# Imported as a module: pytest would try to collect a class named Testbed as tests.
from soundloc.harness import experiment
from soundloc.harness.experiment import Experiment
from soundloc.harness.metrics import compute_metrics
from soundloc.harness.train import do_run
from soundloc.sound_environment import SoundEnvironmentSpec

ROOMS = ("t1__white50__kemar", "t2__white50__kemar")
SHORT = Experiment(
    name="short",
    agent=SarsaSpec(),
    sound_environment=SoundEnvironmentSpec(training_rooms=ROOMS, test_rooms=ROOMS),
    testbed=experiment.Testbed(
        training_episodes=2_000, validate_every=500, validation_episodes=160,
        test_episodes_per_room=400, trajectory_episodes=80,
    ),
    seeds=(3,),
)


@pytest.fixture(scope="module")
def short_run(tmp_path_factory):
    return do_run(SHORT, seed=3, runs_dir=tmp_path_factory.mktemp("runs"))


def npz_contents(path):
    with np.load(path) as contents:
        return {name: contents[name] for name in contents.files}


# AT27 item 1: the same config twice gives the same results

def test_at27_the_same_run_twice_gives_the_same_files(short_run, tmp_path):
    again = do_run(SHORT, seed=3, runs_dir=tmp_path)
    files = sorted(path.relative_to(short_run) for path in short_run.rglob("*") if path.is_file())
    assert files == sorted(path.relative_to(again) for path in again.rglob("*") if path.is_file())

    for file in files:
        if file.suffix == ".npz":
            # Compared by content: .npz files record when they were written.
            first, second = npz_contents(short_run / file), npz_contents(again / file)
            assert first.keys() == second.keys()
            for name in first:
                assert np.array_equal(first[name], second[name], equal_nan=first[name].dtype.kind == "f"), (file, name)
        elif file.name == "summary.json":
            first, second = (json.loads((folder / file).read_text()) for folder in (short_run, again))
            for timing in ("wall_time_s", "training_steps_per_second"):
                del first[timing], second[timing]
            assert first == second
        else:
            assert (short_run / file).read_bytes() == (again / file).read_bytes(), file


def test_the_run_folder_has_everything(short_run):
    for name in ("config.json", "tables.json", "train_summary.npz", "policy_best.npz", "policy_final.npz", "summary.json"):
        assert (short_run / name).exists(), name
    for n_trained in (0, 500, 1000, 1500, 2000):
        assert (short_run / "eval" / f"val__{n_trained}.npz").exists()
    for room in ROOMS:
        assert (short_run / "eval" / f"test__{room}.npz").exists()

    config = json.loads((short_run / "config.json").read_text())
    assert config["agent"]["kind"] == "SarsaSpec"
    assert config["agent"]["settings"]["alpha_start"] == 0.01
    assert config["testbed"]["validate_every"] == 500

    summary = json.loads((short_run / "summary.json").read_text())
    returns = {n: values["mean_return"] for n, values in summary["validation"].items()}
    best = max(returns.values())
    assert returns[str(summary["best_checkpoint"])] == best
    # Ties go to the earlier checkpoint.
    assert summary["best_checkpoint"] == min(int(n) for n, value in returns.items() if value == best)


# AT28: evaluation logs are complete and consistent

@pytest.fixture(scope="module")
def test_file(short_run):
    return npz_contents(short_run / "eval" / f"test__{ROOMS[1]}.npz")


def test_at28_replaying_logged_actions_reproduces_the_trajectory(test_file):
    sound_environment = SHORT.sound_environment.build(seed=3)
    for row, episode_idx in enumerate(test_file["traj_episode_idx"]):
        reading = sound_environment.reset(Split.TEST, int(episode_idx), room=ROOMS[1])
        assert sound_environment.hidden_state().heading_idx == test_file["heading_idx"][row, 0]
        assert np.float32(reading[0]) == test_file["obs_itd_us"][row, 0]
        total = 0.0
        for t in range(1, test_file["action"].shape[1]):
            action = int(test_file["action"][row, t])
            if action == -1:
                break
            reading, reward, _ = sound_environment.step(Action(action))
            total += reward
            hidden_state = sound_environment.hidden_state()
            assert hidden_state.heading_idx == test_file["heading_idx"][row, t]
            if reading is None:
                assert np.isnan(test_file["obs_itd_us"][row, t]) and np.isnan(test_file["reading_itd_us"][row, t])
            else:
                assert (np.float32(reading[0]), np.float32(reading[1])) == (test_file["obs_itd_us"][row, t], test_file["obs_ild_db"][row, t])
                assert np.float32(hidden_state.last_raw_reading[0]) == test_file["reading_itd_us"][row, t]
        assert np.float32(total) == test_file["episode_return"][episode_idx]


def test_at28_returns_follow_from_the_summary(test_file):
    declare_reward = np.where(test_file["declared"], 1000 * (1 - test_file["error_steps"] / 20), 0)
    expected = declare_reward - test_file["n_actions"]
    assert np.allclose(test_file["episode_return"], expected, atol=1e-3)
    assert np.all((test_file["error_steps"] == -1) == ~test_file["declared"])


def test_at28_oracle_return(test_file):
    start_dir = test_file["start_dir"].astype(int)
    steps_to_source = np.minimum(start_dir, 40 - start_dir)
    assert np.array_equal(test_file["oracle_return"], (1000 - (steps_to_source + 1)).astype(np.float32))


def test_at28_starting_directions_are_balanced_in_every_block_of_40(test_file):
    for block in test_file["start_dir"].reshape(-1, 40):
        assert sorted(block) == list(range(40))


def test_at28_summary_matches_the_trajectory(test_file):
    for row, episode_idx in enumerate(test_file["traj_episode_idx"]):
        actions = test_file["action"][row, 1:]
        actions = actions[actions != -1]
        assert len(actions) == test_file["n_actions"][episode_idx]
        assert np.sum(actions == Action.LISTEN) == test_file["n_listens"][episode_idx]
        assert np.sum(actions <= Action.TURN_RIGHT) == test_file["n_turns"][episode_idx]
        assert (actions[-1] == Action.DECLARE) == test_file["declared"][episode_idx]


# The experiment description

def test_experiment_rejects_bad_names_and_seeds():
    with pytest.raises(ValueError):
        Experiment(name="has a space", agent=SarsaSpec())
    with pytest.raises(ValueError):
        Experiment(name="ok", agent=SarsaSpec(), seeds=(1, 1))
    with pytest.raises(ValueError):
        experiment.Testbed(trajectory_episodes=30_000)
    assert len(Experiment(name="ok", agent=SarsaSpec()).seeds) == 30


# AT29 on a real file: completion by direction averages to overall completion, since every
# direction appears equally often.

def test_at29_by_direction_averages_to_overall(test_file):
    metrics = compute_metrics(test_file)
    assert np.mean(metrics.by_direction.completion) == pytest.approx(metrics.completion, abs=1e-9)


def test_summary_has_the_metrics_of_every_test_room(short_run):
    summary = json.loads((short_run / "summary.json").read_text())
    assert set(summary["test"]) == set(ROOMS)
    assert 0 <= summary["test"][ROOMS[0]]["completion"] <= 1
