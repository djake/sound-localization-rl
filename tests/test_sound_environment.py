"""AT3 (in part), AT9, AT15–AT18, and AT19 (validation rooms): the environment on the formula
front end."""
import math
from dataclasses import replace

import numpy as np
import pytest

from soundloc import grid
from soundloc.environment import Action, Split
from soundloc.seeding import episode_draws
from soundloc.experiments.e1 import SOUND_ENVIRONMENT
from soundloc.sound_environment import FormulaFrontEnd, SoundEnvironment

ALL = range(grid.N_DIRECTIONS)
FORMULA = FormulaFrontEnd()


# The spec's environment settings, as written out in E1.
SPEC_SETTINGS = SOUND_ENVIRONMENT.settings


def make_sound_environment(sigma_us=0.0, rooms=("room",), seed=7, eval_seed=11):
    formula_rooms = {name: FORMULA for name in rooms}
    return SoundEnvironment(
        training_rooms=formula_rooms,
        test_rooms=formula_rooms,
        settings=replace(SPEC_SETTINGS, sigma_us=sigma_us),
        seed=seed,
        eval_seed=eval_seed,
    )


def any_draws():
    return episode_draws(seed=0, split=Split.TRAIN, episode_idx=0, step_limit=50, n_rooms=1)


def run(sound_environment, actions):
    """Take the actions in order and return the total reward and the last step's result."""
    total, result = 0.0, None
    for action in actions:
        result = sound_environment.step(action)
        total += result[1]
    return total, result


def turn_the_short_way(heading_idx, source_idx):
    steps = grid.signed_steps(source_idx=source_idx, heading_idx=heading_idx)
    turn = Action.TURN_LEFT if steps > 0 else Action.TURN_RIGHT
    return [turn] * abs(steps)


# AT15: rewards and endings

def test_at15_oracle_return():
    sound_environment = make_sound_environment()
    returns = []
    for heading_idx in ALL:
        for source_idx in ALL:
            sound_environment._reset_to(heading_idx=heading_idx, source_idx=source_idx, room="room", draws=any_draws())
            total, _ = run(sound_environment, turn_the_short_way(heading_idx, source_idx) + [Action.DECLARE])
            d = grid.error_steps(heading_idx, source_idx)
            assert total == pytest.approx(1000 - (d + 1))
            returns.append(total)
    assert np.mean(returns) == pytest.approx(989)


def test_at15_declaring_at_once():
    sound_environment = make_sound_environment()
    returns = []
    for heading_idx in ALL:
        for source_idx in ALL:
            sound_environment._reset_to(heading_idx=heading_idx, source_idx=source_idx, room="room", draws=any_draws())
            total, _ = run(sound_environment, [Action.DECLARE])
            d = grid.error_steps(heading_idx, source_idx)
            assert total == pytest.approx(1000 * (1 - d / 20) - 1)
            returns.append(total)
    assert np.mean(returns) == pytest.approx(499)


def test_at15_without_partial_credit_only_the_right_heading_earns_anything():
    sound_environment = make_sound_environment()
    sound_environment.settings = replace(SPEC_SETTINGS, sigma_us=0.0, partial_credit=False)
    for source_idx in ALL:
        sound_environment._reset_to(heading_idx=0, source_idx=source_idx, room="room", draws=any_draws())
        assert sound_environment.step(Action.DECLARE)[1] == (999 if source_idx == 0 else -1)


def test_at15_step_limit():
    sound_environment = make_sound_environment()
    sound_environment._reset_to(heading_idx=0, source_idx=0, room="room", draws=any_draws())
    total, (reading, _, is_terminal) = run(sound_environment, [Action.LISTEN] * 50)
    assert total == -50
    assert is_terminal and reading is None


def test_at15_one_step_off_and_last_action_declare():
    sound_environment = make_sound_environment()
    sound_environment._reset_to(heading_idx=0, source_idx=1, room="room", draws=any_draws())
    assert sound_environment.step(Action.DECLARE)[1] == pytest.approx(949)

    sound_environment._reset_to(heading_idx=0, source_idx=0, room="room", draws=any_draws())
    total, (_, _, is_terminal) = run(sound_environment, [Action.LISTEN] * 49 + [Action.DECLARE])
    assert total == pytest.approx(950)
    assert is_terminal


# AT16: readings follow actions

def test_at16_readings_follow_the_head():
    sound_environment = make_sound_environment()
    start = sound_environment._reset_to(heading_idx=10, source_idx=14, room="room", draws=any_draws())
    assert start == FORMULA.reading(heading_idx=10, source_idx=14, burst_choice=0)

    after_left, _, _ = sound_environment.step(Action.TURN_LEFT)
    assert after_left == FORMULA.reading(heading_idx=11, source_idx=14, burst_choice=0)
    after_listen, _, _ = sound_environment.step(Action.LISTEN)
    assert after_listen == after_left
    after_right, _, _ = sound_environment.step(Action.TURN_RIGHT)
    assert after_right == start


def test_at16_step_returns_a_reading_a_float_and_a_bool():
    sound_environment = make_sound_environment(sigma_us=20)
    sound_environment.reset(Split.TRAIN, 0)
    reading, reward, is_terminal = sound_environment.step(Action.LISTEN)
    assert isinstance(reading, tuple) and len(reading) == 2
    assert all(type(value) is float for value in reading)
    assert type(reward) is float and type(is_terminal) is bool
    reading, reward, is_terminal = sound_environment.step(Action.DECLARE)
    assert reading is None and type(reward) is float and is_terminal is True


# AT17: internal noise

def readings(sigma_us, actions):
    sound_environment = make_sound_environment(sigma_us=sigma_us)
    observed = [sound_environment.reset(Split.TRAIN, 5)]
    for action in actions:
        observed.append(sound_environment.step(action)[0])
    return np.array(observed)


def test_at17_noise_scales_with_sigma():
    actions = [Action.TURN_LEFT, Action.LISTEN, Action.TURN_RIGHT, Action.LISTEN]
    noise_at_40 = readings(40, actions) - readings(0, actions)
    noise_at_20 = readings(20, actions) - readings(0, actions)
    assert np.allclose(noise_at_40, 2 * noise_at_20, atol=1e-9)


def test_at17_noise_has_the_right_size():
    sound_environment = make_sound_environment(sigma_us=20)
    itd_noise, ild_noise = [], []
    for episode_idx in range(20_000):
        itd_us, ild_db = sound_environment.reset(Split.TRAIN, episode_idx)
        hidden_state = sound_environment.hidden_state()
        raw_itd_us, raw_ild_db = hidden_state.last_raw_reading
        itd_noise.append(itd_us - raw_itd_us)
        ild_noise.append(ild_db - raw_ild_db)
    assert abs(np.mean(itd_noise)) < 1 and abs(np.std(itd_noise) / 20 - 1) < 0.05
    assert abs(np.mean(ild_noise)) < 0.05 and abs(np.std(ild_noise) / 0.5 - 1) < 0.05
    assert abs(np.corrcoef(itd_noise, ild_noise)[0, 1]) < 0.02


# AT18: misuse fails loudly

def test_at18_bad_actions():
    sound_environment = make_sound_environment()
    sound_environment.reset(Split.TRAIN, 0)
    for bad in (4, -1, True, 1.0, "1"):
        with pytest.raises(ValueError):
            sound_environment.step(bad)
    sound_environment.step(np.int64(2))  # numpy integers are fine


def test_at18_bad_order_of_calls():
    sound_environment = make_sound_environment()
    with pytest.raises(RuntimeError):
        sound_environment.step(Action.LISTEN)
    sound_environment.reset(Split.TRAIN, 0)
    sound_environment.step(Action.DECLARE)
    with pytest.raises(RuntimeError):
        sound_environment.step(Action.LISTEN)


def test_at18_rooms_and_splits():
    sound_environment = make_sound_environment()
    with pytest.raises(ValueError):
        sound_environment.reset(Split.TEST, 0)
    with pytest.raises(ValueError):
        sound_environment.reset(Split.TRAIN, 0, room="room")
    with pytest.raises(ValueError):
        sound_environment.reset(Split.TEST, 0, room="not a room")


def test_at18_bad_settings():
    for bad in (dict(sigma_us=-1), dict(step_limit=0), dict(declare_scale=0), dict(step_cost=-1)):
        with pytest.raises(ValueError):
            replace(SPEC_SETTINGS, **bad)


# AT9 and AT19: evaluation starts and validation rooms are balanced

@pytest.mark.parametrize("split", [Split.VALIDATION, Split.TEST])
def test_at9_every_block_of_40_covers_every_starting_direction(split):
    sound_environment = make_sound_environment()
    room = "room" if split == Split.TEST else None
    for block_start in (0, 40, 400):
        starts, headings = set(), set()
        for episode_idx in range(block_start, block_start + 40):
            sound_environment.reset(split, episode_idx, room=room)
            hidden_state = sound_environment.hidden_state()
            starts.add(grid.relative_idx(source_idx=hidden_state.source_idx, heading_idx=hidden_state.heading_idx))
            headings.add(hidden_state.heading_idx)
        assert starts == set(ALL)
        assert len(headings) > 1


def test_at19_validation_gives_each_room_seven_blocks():
    sound_environment = make_sound_environment(rooms=("t1", "t2", "t3", "t4"))
    rooms_by_block = []
    for block in range(28):
        rooms = set()
        for episode_idx in range(block * 40, block * 40 + 40):
            sound_environment.reset(Split.VALIDATION, episode_idx)
            rooms.add(sound_environment.hidden_state().room)
        assert len(rooms) == 1
        rooms_by_block.append(rooms.pop())
    assert {room: rooms_by_block.count(room) for room in ("t1", "t2", "t3", "t4")} == {"t1": 7, "t2": 7, "t3": 7, "t4": 7}


# AT3, items 2 and 4 (items 1 and 3 need agents and the harness)

def test_at3_same_episode_same_actions_same_readings():
    actions = [Action.TURN_LEFT, Action.LISTEN, Action.TURN_LEFT, Action.TURN_RIGHT, Action.LISTEN]
    first = readings(80, actions)
    second = readings(80, actions)
    assert np.array_equal(first, second)


def test_at3_changing_the_seed_changes_the_starts():
    def starts(seed):
        sound_environment = make_sound_environment(seed=seed)
        result = []
        for episode_idx in range(20):
            sound_environment.reset(Split.TRAIN, episode_idx)
            hidden_state = sound_environment.hidden_state()
            result.append((hidden_state.heading_idx, hidden_state.source_idx))
        return result
    assert starts(7) != starts(8)
