"""AT8 and AT19 (the draw itself): the episode random streams."""
import math

import numpy as np

from soundloc.environment import Split
from soundloc.seeding import agent_rng, episode_draws


def draws(seed=7, split=Split.TRAIN, episode_idx=3, step_limit=50, n_rooms=4):
    return episode_draws(seed=seed, split=split, episode_idx=episode_idx, step_limit=step_limit, n_rooms=n_rooms, n=40)


def same(first, second):
    return (
        first.start_heading_idx == second.start_heading_idx
        and first.training_source_idx == second.training_source_idx
        and np.array_equal(first.burst_choice, second.burst_choice)
        and np.array_equal(first.itd_noise, second.itd_noise)
        and np.array_equal(first.ild_noise, second.ild_noise)
        and first.training_room_idx == second.training_room_idx
    )


def test_at8_same_arguments_same_draws():
    assert same(draws(), draws())


def test_at8_seed_split_and_episode_each_change_the_draws():
    assert not same(draws(), draws(seed=8))
    assert not same(draws(), draws(split=Split.VALIDATION))
    assert not same(draws(), draws(episode_idx=4))


def test_at8_no_hidden_state_between_calls():
    episode_3_first = draws(episode_idx=3)
    draws(episode_idx=5)
    assert same(draws(episode_idx=3), episode_3_first)


def test_at8_the_agent_stream_is_separate():
    before = draws(seed=7)
    rng = agent_rng(7)
    rng.random(1000)
    assert same(draws(seed=7), before)


def test_at8_lengths_and_ranges():
    episode = draws(step_limit=50)
    assert len(episode.burst_choice) == len(episode.itd_noise) == len(episode.ild_noise) == 51
    assert np.all((episode.burst_choice >= 0) & (episode.burst_choice < 1))


def test_at8_values_recorded_in_the_spikes():
    # Recorded with numpy 2.5.4 in the Room recheck and Learning pilot spikes (grid_and_seeding.md).
    test_episode = draws(seed=20261116, split=Split.TEST, episode_idx=0)
    assert (test_episode.start_heading_idx, test_episode.training_source_idx) == (29, 38)
    assert math.isclose(test_episode.burst_choice[0], 0.98271501843, abs_tol=1e-11)
    assert math.isclose(test_episode.itd_noise[0], 0.34059909270, abs_tol=1e-11)

    training_episode = draws(seed=7, split=Split.TRAIN, episode_idx=3)
    assert (training_episode.start_heading_idx, training_episode.training_source_idx) == (20, 39)
    assert math.isclose(training_episode.burst_choice[0], 0.344005958313, abs_tol=1e-12)
    assert math.isclose(training_episode.itd_noise[0], -0.068573534509, abs_tol=1e-12)


def test_at19_room_count_does_not_change_the_other_draws():
    one_room, four_rooms = draws(n_rooms=1), draws(n_rooms=4)
    assert one_room.start_heading_idx == four_rooms.start_heading_idx
    assert one_room.training_source_idx == four_rooms.training_source_idx
    assert np.array_equal(one_room.burst_choice, four_rooms.burst_choice)
    assert np.array_equal(one_room.itd_noise, four_rooms.itd_noise)
    assert np.array_equal(one_room.ild_noise, four_rooms.ild_noise)


def test_at19_training_rooms_are_drawn_evenly():
    rooms = [draws(episode_idx=k).training_room_idx for k in range(40_000)]
    shares = np.bincount(rooms, minlength=4) / len(rooms)
    assert np.all(np.abs(shares - 0.25) < 0.01)


def test_at19_itd_and_ild_noise_are_uncorrelated():
    itd = np.array([draws(episode_idx=k).itd_noise[0] for k in range(20_000)])
    ild = np.array([draws(episode_idx=k).ild_noise[0] for k in range(20_000)])
    assert abs(np.corrcoef(itd, ild)[0, 1]) < 0.02
