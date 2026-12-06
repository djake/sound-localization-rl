"""AT22: the state builder matches its definition. Also the schedules."""
import pytest

from soundloc.agents.schedules import LinearSchedule
from soundloc.agents.states import N_STATES, IldBin, ItdBin, StateBuilder, StateParts
from soundloc.environment import Action

EDGES = dict(itd_center_edge_us=40.0, itd_far_edge_us=260.0, ild_edge_db=1.0)
CENTERED = (0.0, 0.0)
# One ITD value inside each ITD bin, and one ILD value inside each ILD bin.
ITD_IN_BIN = {ItdBin.FAR_RIGHT: -400.0, ItdBin.RIGHT: -100.0, ItdBin.CENTER: 0.0, ItdBin.LEFT: 100.0, ItdBin.FAR_LEFT: 400.0}
ILD_IN_BIN = {IldBin.RIGHT: -3.0, IldBin.CENTER: 0.0, IldBin.LEFT: 3.0}
ONE_READING_PER_BIN_PAIR = [(itd_us, ild_db) for itd_us in ITD_IN_BIN.values() for ild_db in ILD_IN_BIN.values()]


# AT22 item 1: scripted sequences

def test_at22_centered_first_reading_is_362():
    assert StateBuilder(**EDGES).reset(CENTERED) == 362


def test_at22_a_listen_moves_the_index_by_5():
    state_builder = StateBuilder(**EDGES)
    first = state_builder.reset(CENTERED)
    assert state_builder.update(Action.LISTEN, CENTERED) == first + 5


def test_at22_listens_cap_at_3_but_the_means_keep_updating():
    state_builder = StateBuilder(**EDGES)
    state_builder.reset(CENTERED)
    for _ in range(3):
        state_builder.update(Action.LISTEN, CENTERED)
    assert state_builder.parts().listens == 3

    # A fourth listen: 4 readings of 0 and one of 1,000 µs average 200 µs, which is "left".
    state_builder.update(Action.LISTEN, (1000.0, 0.0))
    assert state_builder.parts().listens == 3
    assert state_builder.parts().itd_bin == ItdBin.LEFT


def test_at22_turning_left_from_a_centered_heading():
    state_builder = StateBuilder(**EDGES)
    state_builder.reset(CENTERED)
    state_after_turn = state_builder.update(Action.TURN_LEFT, CENTERED)
    tail = 20 * (ItdBin.CENTER + 1) + 120
    assert state_after_turn == ItdBin.CENTER + tail + 360 * IldBin.CENTER


def test_at22_a_turn_remembers_the_mean_before_it_and_starts_afresh():
    state_builder = StateBuilder(**EDGES)
    state_builder.reset((100.0, 0.0))
    state_builder.update(Action.LISTEN, (-100.0, 0.0))     # mean 0: centered
    state_builder.update(Action.TURN_RIGHT, (-400.0, -3.0))
    assert state_builder.parts() == StateParts(
        itd_bin=ItdBin.FAR_RIGHT, listens=0, previous_itd_bin=ItdBin.CENTER,
        last_turn=Action.TURN_RIGHT, ild_bin=IldBin.RIGHT,
    )


def test_at22_declare_is_not_an_update():
    state_builder = StateBuilder(**EDGES)
    state_builder.reset(CENTERED)
    with pytest.raises(ValueError):
        state_builder.update(Action.DECLARE, CENTERED)


# AT22 items 2 and 4: every reachable state

def every_reachable_state():
    """Drive the builder through every combination of first reading, turn (or none), reading on
    arrival, and number of listens. Repeating the same reading keeps each mean in its bin."""
    reachable = set()
    for first in ONE_READING_PER_BIN_PAIR:
        for n_listens in range(5):
            state_builder = StateBuilder(**EDGES)
            state = state_builder.reset(first)
            for _ in range(n_listens):
                state = state_builder.update(Action.LISTEN, first)
            reachable.add(state)

        for turn in (Action.TURN_LEFT, Action.TURN_RIGHT):
            for arrival in ONE_READING_PER_BIN_PAIR:
                for n_listens in range(5):
                    state_builder = StateBuilder(**EDGES)
                    state_builder.reset(first)
                    state = state_builder.update(turn, arrival)
                    for _ in range(n_listens):
                        state = state_builder.update(Action.LISTEN, arrival)
                    reachable.add(state)
    return reachable


def test_at22_exactly_660_states_can_occur():
    reachable = every_reachable_state()
    assert len(reachable) == 660
    assert all(0 <= state < N_STATES for state in reachable)


def test_at22_every_reachable_state_round_trips_and_has_its_own_description():
    reachable = every_reachable_state()
    for state in reachable:
        assert StateParts.from_index(state).index == state
    state_builder = StateBuilder(**EDGES)
    descriptions = {state_builder.describe(state) for state in reachable}
    assert len(descriptions) == 660
    assert state_builder.describe(362) == "ITD center, ILD center, 0 listens, no turn yet"


def test_at22_states_that_cannot_occur_are_rejected():
    # A previous bin with no turn: tail units 1 … 5.
    with pytest.raises(ValueError):
        StateParts.from_index(20)
    with pytest.raises(ValueError):
        StateParts.from_index(N_STATES)


# AT22 item 3: readings exactly on an edge fall in the bin nearer the center

STATE_BUILDER = StateBuilder(**EDGES)


def test_at22_edges_fall_toward_the_center():
    assert STATE_BUILDER.itd_bin(40.0) == STATE_BUILDER.itd_bin(-40.0) == ItdBin.CENTER
    assert STATE_BUILDER.itd_bin(260.0) == ItdBin.LEFT
    assert STATE_BUILDER.itd_bin(-260.0) == ItdBin.RIGHT
    assert STATE_BUILDER.ild_bin(1.0) == STATE_BUILDER.ild_bin(-1.0) == IldBin.CENTER
    assert STATE_BUILDER.itd_bin(40.001) == ItdBin.LEFT
    assert STATE_BUILDER.ild_bin(-1.001) == IldBin.RIGHT


def test_bad_edges():
    for bad in (dict(itd_center_edge_us=0), dict(itd_center_edge_us=300), dict(ild_edge_db=-1)):
        with pytest.raises(ValueError):
            StateBuilder(**(EDGES | bad))


# Schedules

def test_linear_schedule():
    alpha = LinearSchedule(start=0.1, end=0.01, steps=200_000)
    assert alpha.value(0) == 0.1
    assert alpha.value(100_000) == pytest.approx(0.055)
    assert alpha.value(200_000) == pytest.approx(0.01)
    assert alpha.value(1_000_000) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        alpha.value(-1)
    with pytest.raises(ValueError):
        LinearSchedule(start=0.1, end=0.01, steps=0)
