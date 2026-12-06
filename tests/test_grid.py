"""AT2 and AT7: the grid helpers."""
import math

import pytest

from soundloc import grid
from soundloc.environment import Action

ALL = range(grid.N_DIRECTIONS)


def test_at2_index_angle_round_trip():
    for idx in ALL:
        assert grid.deg_to_idx(math.degrees(grid.idx_to_rad(idx))) == idx


def test_at2_error_wraps_the_short_way_round():
    assert math.isclose(math.degrees(grid.error_rad(39, 0)), 9.0)
    for i in ALL:
        for j in ALL:
            expected_deg = min(abs(i - j), 40 - abs(i - j)) * 9
            assert math.isclose(math.degrees(grid.error_rad(i, j)), expected_deg, abs_tol=1e-9)


def test_at7_signed_steps_range_and_inverse():
    for source_idx in ALL:
        for heading_idx in ALL:
            steps = grid.signed_steps(source_idx=source_idx, heading_idx=heading_idx)
            assert -19 <= steps <= 20
            assert (steps == 20) == (grid.error_steps(source_idx, heading_idx) == 20)
            assert grid.wrap_idx(heading_idx + steps) == source_idx


def test_at7_left_is_positive():
    for source_idx in range(1, 20):
        assert grid.signed_steps(source_idx=source_idx, heading_idx=0) > 0
    for source_idx in range(21, 40):
        assert grid.signed_steps(source_idx=source_idx, heading_idx=0) < 0


def test_at7_error_steps_is_symmetric_and_unsigned():
    for i in ALL:
        for j in ALL:
            assert grid.error_steps(i, j) == abs(grid.signed_steps(source_idx=i, heading_idx=j))
            assert grid.error_steps(i, j) == grid.error_steps(j, i)


def test_at7_actions_move_the_heading():
    assert grid.apply_action(39, Action.TURN_LEFT) == 0
    assert grid.apply_action(0, Action.TURN_RIGHT) == 39
    assert grid.apply_action(7, Action.LISTEN) == 7
    assert grid.apply_action(7, Action.DECLARE) == 7


def test_at7_turning_left_moves_the_source_right():
    source_idx = 5
    for heading_idx in ALL:
        before = grid.signed_steps(source_idx=source_idx, heading_idx=heading_idx)
        after = grid.signed_steps(source_idx=source_idx, heading_idx=grid.apply_action(heading_idx, Action.TURN_LEFT))
        assert after == (20 if before == -19 else before - 1)


def test_off_grid_inputs_are_rejected():
    with pytest.raises(ValueError):
        grid.deg_to_idx(4.5)
    with pytest.raises(ValueError):
        grid.error_steps(40, 0)
    with pytest.raises(ValueError):
        grid.relative_idx(source_idx=0, heading_idx=0, n=39)
    assert grid.deg_to_idx(360) == 0
    assert grid.deg_to_idx(-9) == 39
