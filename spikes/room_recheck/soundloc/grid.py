"""Angle and grid-index helpers (spec/components/grid_and_seeding.md section 1).

Directions are integer grid indices 0..n-1; index i means i*360/n degrees,
counter-clockwise positive. Turn left adds 1 to the heading index.
"""
import math
import operator

TURN_LEFT, TURN_RIGHT, LISTEN, DECLARE = 0, 1, 2, 3


def _n(n):
    if n <= 0 or n % 2:
        raise ValueError(f"n must be a positive even integer, got {n}")
    return n


def _idx(i, n, name="index"):
    i = operator.index(i)
    if not 0 <= i < n:
        raise ValueError(f"{name} {i} is outside 0..{n - 1}")
    return i


def wrap_idx(i, *, n=40):
    return operator.index(i) % _n(n)


def idx_to_deg(idx, *, n=40):
    return _idx(idx, _n(n)) * 360.0 / n


def idx_to_rad(idx, *, n=40):
    return _idx(idx, _n(n)) * 2.0 * math.pi / n


def deg_to_idx(deg, *, n=40):
    step = 360.0 / _n(n)
    d = float(deg) % 360.0
    i = round(d / step)
    if abs(d - i * step) > 1e-6:
        raise ValueError(f"{deg} deg is not on the {step} deg grid")
    return i % n


def relative_idx(source_idx, heading_idx, *, n=40):
    _n(n)
    return (_idx(source_idx, n, "source_idx") - _idx(heading_idx, n, "heading_idx")) % n


def signed_steps(source_idx, heading_idx, *, n=40):
    r = relative_idx(source_idx, heading_idx, n=n)
    return r if r <= n // 2 else r - n


def relative_angle_rad(source_idx, heading_idx, *, n=40):
    return signed_steps(source_idx, heading_idx, n=n) * 2.0 * math.pi / n


def error_steps(a_idx, b_idx, *, n=40):
    return abs(signed_steps(a_idx, b_idx, n=n))


def error_rad(a_idx, b_idx, *, n=40):
    return error_steps(a_idx, b_idx, n=n) * 2.0 * math.pi / n


def apply_action(heading_idx, action, *, n=40):
    h = _idx(heading_idx, _n(n), "heading_idx")
    if action == TURN_LEFT:
        return (h + 1) % n
    if action == TURN_RIGHT:
        return (h - 1) % n
    if action in (LISTEN, DECLARE):
        return h
    raise ValueError(f"unknown action {action!r}")
