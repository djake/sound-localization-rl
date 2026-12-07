"""Directions on the grid, and the arithmetic on them.

Headings and source positions are both indices into N_DIRECTIONS directions, evenly spaced and
counted counter-clockwise from the room's x axis (spec §4.1, §5): index 0 is 0 degrees, index 1 is
9 degrees, and so on round to index 39 at 351 degrees. Every wrap-around (39 + 1 = 0) and every
"which way is left" question is answered here, so no other module has to.

The grid is fixed: every room table has one row and column per direction, and a turn is one step.
"""
import math
from typing import assert_never

from soundloc.environment import Action, DirectionIdx

# 40 directions, 9 degrees apart (spec §4.2).
N_DIRECTIONS = 40
# Directly behind: half way round.
BEHIND_STEPS = N_DIRECTIONS // 2


def _check_idx(idx: int) -> None:
    if not 0 <= idx < N_DIRECTIONS:
        raise ValueError(f"direction index must be in 0 … {N_DIRECTIONS - 1}, got {idx}")


def wrap_idx(idx: int) -> DirectionIdx:
    """Any integer, wrapped onto the grid: 40 wraps to 0 and -1 wraps to 39."""
    return idx % N_DIRECTIONS


def idx_to_deg(idx: DirectionIdx) -> float:
    """The direction's angle in degrees, in [0, 360)."""
    _check_idx(idx)
    return idx * 360 / N_DIRECTIONS


def idx_to_rad(idx: DirectionIdx) -> float:
    """The direction's angle in radians, in [0, 2π)."""
    return math.radians(idx_to_deg(idx))


def deg_to_idx(deg: float) -> DirectionIdx:
    """The index of the direction at deg degrees. 360 is 0, and -9 is 351.

    Raises ValueError if deg is not on the grid, because rounding to the nearest direction would
    hide a value written for a different grid.
    """
    steps = (deg % 360) * N_DIRECTIONS / 360
    nearest = round(steps)
    if abs(steps - nearest) * 360 / N_DIRECTIONS > 1e-6:
        raise ValueError(f"{deg} degrees is not one of the {N_DIRECTIONS} grid directions")
    return nearest % N_DIRECTIONS


def relative_idx(*, source_idx: DirectionIdx, heading_idx: DirectionIdx) -> DirectionIdx:
    """The source's direction relative to the nose, as an index: 0 is straight ahead, 20 is
    directly behind, and indices below 20 are to the left."""
    _check_idx(source_idx)
    _check_idx(heading_idx)
    return (source_idx - heading_idx) % N_DIRECTIONS


def signed_steps(*, source_idx: DirectionIdx, heading_idx: DirectionIdx) -> int:
    """The source's direction relative to the nose, as a signed number of steps: positive to the
    left, negative to the right.

    Runs from -19 to 20. Directly behind has no side, so it is given the positive value 20. This
    is the angle φ of spec §4.1, counted in grid steps.
    """
    relative = relative_idx(source_idx=source_idx, heading_idx=heading_idx)
    return relative if relative <= BEHIND_STEPS else relative - N_DIRECTIONS


def relative_angle_rad(*, source_idx: DirectionIdx, heading_idx: DirectionIdx) -> float:
    """φ in radians, in (-π, π]: the source's direction relative to the nose, positive to the left."""
    return signed_steps(source_idx=source_idx, heading_idx=heading_idx) * 2 * math.pi / N_DIRECTIONS


def error_steps(a_idx: DirectionIdx, b_idx: DirectionIdx) -> int:
    """How many steps apart two directions are, going the short way round: 0 to 20."""
    _check_idx(a_idx)
    _check_idx(b_idx)
    apart = abs(a_idx - b_idx)
    return min(apart, N_DIRECTIONS - apart)


def error_rad(a_idx: DirectionIdx, b_idx: DirectionIdx) -> float:
    """How far apart two directions are, going the short way round, in radians: 0 to π. This is
    Δθ in the declaration reward (spec §4.6)."""
    return error_steps(a_idx, b_idx) * 2 * math.pi / N_DIRECTIONS


def apply_action(heading_idx: DirectionIdx, action: Action) -> DirectionIdx:
    """The heading after an action. Left is counter-clockwise, so it adds 1. Listening and
    declaring leave the heading where it is."""
    _check_idx(heading_idx)
    match action:
        case Action.TURN_LEFT:
            return (heading_idx + 1) % N_DIRECTIONS
        case Action.TURN_RIGHT:
            return (heading_idx - 1) % N_DIRECTIONS
        case Action.LISTEN | Action.DECLARE:
            return heading_idx
        case _:
            assert_never(action)
