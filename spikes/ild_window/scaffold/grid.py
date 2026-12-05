"""Grid helpers, written from spec/components/grid_and_seeding.md section 1.

Directions are integer grid indices 0 .. n-1. Index i means i * 360/n degrees,
counter-clockwise (positive = to the left). Turn left adds 1 to the heading.
"""
import math

N_DIRECTIONS = 40

# Action codes (spec/components/interfaces.md section 4).
TURN_LEFT = 0
TURN_RIGHT = 1
LISTEN = 2
DECLARE = 3
N_ACTIONS = 4
ACTION_NAMES = ("turn_left", "turn_right", "listen", "declare")


def _check_n(n):
    if not isinstance(n, int) or n <= 0 or n % 2 != 0:
        raise ValueError(f"n must be a positive even integer, got {n!r}")


def _check_idx(i, n):
    if not (0 <= i < n):
        raise ValueError(f"grid index {i!r} is outside 0..{n - 1}")


def wrap_idx(i, *, n=N_DIRECTIONS):
    _check_n(n)
    return int(i) % n


def idx_to_deg(idx, *, n=N_DIRECTIONS):
    _check_n(n)
    _check_idx(idx, n)
    return idx * 360.0 / n


def idx_to_rad(idx, *, n=N_DIRECTIONS):
    _check_n(n)
    _check_idx(idx, n)
    return idx * 2.0 * math.pi / n


def deg_to_idx(deg, *, n=N_DIRECTIONS):
    _check_n(n)
    step = 360.0 / n
    d = float(deg) % 360.0
    k = round(d / step)
    if abs(d - k * step) > 1e-6:
        raise ValueError(f"{deg!r} degrees is not on the {n}-direction grid")
    return int(k) % n


def relative_idx(source_idx, heading_idx, *, n=N_DIRECTIONS):
    """(source - heading) mod n. 0 is straight ahead, n/2 is directly behind."""
    _check_n(n)
    _check_idx(source_idx, n)
    _check_idx(heading_idx, n)
    return (source_idx - heading_idx) % n


def signed_steps(source_idx, heading_idx, *, n=N_DIRECTIONS):
    """Signed steps from heading to source, in -(n/2 - 1) .. n/2. Positive = left."""
    r = relative_idx(source_idx, heading_idx, n=n)
    return r if r <= n // 2 else r - n


def relative_angle_rad(source_idx, heading_idx, *, n=N_DIRECTIONS):
    """phi of spec 4.1, in (-pi, pi]."""
    return signed_steps(source_idx, heading_idx, n=n) * 2.0 * math.pi / n


def error_steps(a_idx, b_idx, *, n=N_DIRECTIONS):
    return abs(signed_steps(a_idx, b_idx, n=n))


def error_rad(a_idx, b_idx, *, n=N_DIRECTIONS):
    return error_steps(a_idx, b_idx, n=n) * 2.0 * math.pi / n


def apply_action(heading_idx, action, *, n=N_DIRECTIONS):
    _check_n(n)
    _check_idx(heading_idx, n)
    if action == TURN_LEFT:
        return (heading_idx + 1) % n
    if action == TURN_RIGHT:
        return (heading_idx - 1) % n
    if action == LISTEN or action == DECLARE:
        return heading_idx
    raise ValueError(f"unknown action {action!r}")
