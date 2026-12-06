"""Directions on the grid, and the arithmetic on them.

Headings and source positions are both indices into N_DIRECTIONS directions, evenly spaced and
counted counter-clockwise from the room's x axis (spec §4.1, §5): index 0 is 0 degrees, index 1 is
9 degrees, and so on round to index 39 at 351 degrees. Every wrap-around (39 + 1 = 0) and every
"which way is left" question is answered here, so no other module has to.

Every function takes the number of directions as the keyword n, which must be even so that the
direction directly behind is on the grid.
"""
import math
from typing import assert_never

from soundloc.environment import Action, DirectionIdx

# 40 directions, 9 degrees apart (spec §4.2).
N_DIRECTIONS = 40


def _check_n(n: int) -> None:
    if n < 2 or n % 2 != 0:
        raise ValueError(f"the number of directions must be even and at least 2, got {n}")


def _check_idx(idx: int, n: int) -> None:
    if not 0 <= idx < n:
        raise ValueError(f"direction index must be in 0 … {n - 1}, got {idx}")


def wrap_idx(idx: int, *, n: int = N_DIRECTIONS) -> DirectionIdx:
    """Any integer, wrapped onto the grid: n wraps to 0 and -1 wraps to n - 1."""
    _check_n(n)
    return idx % n


def idx_to_deg(idx: DirectionIdx, *, n: int = N_DIRECTIONS) -> float:
    """The direction's angle in degrees, in [0, 360)."""
    _check_n(n)
    _check_idx(idx, n)
    return idx * 360 / n


def idx_to_rad(idx: DirectionIdx, *, n: int = N_DIRECTIONS) -> float:
    """The direction's angle in radians, in [0, 2π)."""
    return math.radians(idx_to_deg(idx, n=n))


def deg_to_idx(deg: float, *, n: int = N_DIRECTIONS) -> DirectionIdx:
    """The index of the direction at deg degrees. 360 is 0, and -9 is 351.

    Raises ValueError if deg is not on the grid, because rounding to the nearest direction would
    hide a config written for a different grid.
    """
    _check_n(n)
    steps = (deg % 360) * n / 360
    nearest = round(steps)
    if abs(steps - nearest) * 360 / n > 1e-6:
        raise ValueError(f"{deg} degrees is not one of the {n} grid directions")
    return nearest % n


def relative_idx(*, source_idx: DirectionIdx, heading_idx: DirectionIdx, n: int = N_DIRECTIONS) -> DirectionIdx:
    """The source's direction relative to the nose, as an index: 0 is straight ahead, n/2 is
    directly behind, and indices below n/2 are to the left."""
    _check_n(n)
    _check_idx(source_idx, n)
    _check_idx(heading_idx, n)
    return (source_idx - heading_idx) % n


def signed_steps(*, source_idx: DirectionIdx, heading_idx: DirectionIdx, n: int = N_DIRECTIONS) -> int:
    """The source's direction relative to the nose, as a signed number of steps: positive to the
    left, negative to the right.

    Runs from -(n/2 - 1) to n/2. Directly behind has no side, so it is given the positive value
    n/2. This is the angle φ of spec §4.1, counted in grid steps.
    """
    relative = relative_idx(source_idx=source_idx, heading_idx=heading_idx, n=n)
    return relative if relative <= n // 2 else relative - n


def relative_angle_rad(*, source_idx: DirectionIdx, heading_idx: DirectionIdx, n: int = N_DIRECTIONS) -> float:
    """φ in radians, in (-π, π]: the source's direction relative to the nose, positive to the left."""
    return signed_steps(source_idx=source_idx, heading_idx=heading_idx, n=n) * 2 * math.pi / n


def error_steps(a_idx: DirectionIdx, b_idx: DirectionIdx, *, n: int = N_DIRECTIONS) -> int:
    """How many steps apart two directions are, going the short way round: 0 to n/2."""
    _check_n(n)
    _check_idx(a_idx, n)
    _check_idx(b_idx, n)
    apart = abs(a_idx - b_idx)
    return min(apart, n - apart)


def error_rad(a_idx: DirectionIdx, b_idx: DirectionIdx, *, n: int = N_DIRECTIONS) -> float:
    """How far apart two directions are, going the short way round, in radians: 0 to π. This is
    Δθ in the declaration reward (spec §4.6)."""
    return error_steps(a_idx, b_idx, n=n) * 2 * math.pi / n


def apply_action(heading_idx: DirectionIdx, action: Action, *, n: int = N_DIRECTIONS) -> DirectionIdx:
    """The heading after an action. Left is counter-clockwise, so it adds 1. Listening and
    declaring leave the heading where it is."""
    _check_n(n)
    _check_idx(heading_idx, n)
    match action:
        case Action.TURN_LEFT:
            return (heading_idx + 1) % n
        case Action.TURN_RIGHT:
            return (heading_idx - 1) % n
        case Action.LISTEN | Action.DECLARE:
            return heading_idx
        case _:
            assert_never(action)
