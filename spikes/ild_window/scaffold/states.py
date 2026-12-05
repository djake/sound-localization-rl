"""Tabular state builders for readings obs = (itd_us, ild_db). No learning rule here.

B   : spec 4.7 Option B on the ITD component, exactly as spikes/learning_pilot/scaffold/states.py
      (bin of the mean ITD at the current heading since the last turn, listens here capped
      at 3, bin of the final mean at the previous heading or none, last turn or none).
      360 states, 220 reachable.
BI  : draft (c): B plus the ILD bin (right / center / left) of the mean ILD at the current
      heading (same averaging as the ITD mean). 1080 states, 660 reachable.
      index = B index + 360 * ild_bin.
ITD bins: the 5 of spec 4.4 (edges +/-40, +/-260 us). ILD bins: center when |mean| <= edge.
"""
from .grid import TURN_LEFT, LISTEN

BIN_NAMES = ("far_right", "right", "center", "left", "far_left")
ILD_BIN_NAMES = ("ild_right", "ild_center", "ild_left")
CENTER_EDGE_US = 40.0
FAR_EDGE_US = 260.0


def bin_of(x):
    if x < -FAR_EDGE_US:
        return 0
    if x < -CENTER_EDGE_US:
        return 1
    if x <= CENTER_EDGE_US:
        return 2
    if x <= FAR_EDGE_US:
        return 3
    return 4


def ild_bin_of(x, edge):
    if x < -edge:
        return 0
    if x <= edge:
        return 1
    return 2


class OptionB:
    name = "B"
    n_states = 360
    LISTEN_CAP = 3

    def __init__(self, ild_edge_db=None):
        self.edge = ild_edge_db

    def reset(self, obs):
        self._si, self._sl = obs
        self._count = 1
        self._listens = 0
        self._tail = 0
        return self._index()

    def update(self, action, obs):
        if action == LISTEN:
            self._si += obs[0]
            self._sl += obs[1]
            self._count += 1
            if self._listens < self.LISTEN_CAP:
                self._listens += 1
        else:
            prev_bin = bin_of(self._si / self._count)
            self._tail = 20 * (prev_bin + 1) + 120 * (1 if action == TURN_LEFT else 2)
            self._si, self._sl = obs
            self._count = 1
            self._listens = 0
        return self._index()

    def _index(self):
        return bin_of(self._si / self._count) + 5 * self._listens + self._tail

    def describe(self, s):
        b, listens, pb, turn = s % 5, (s // 5) % 4, (s // 20) % 6, (s // 120) % 3
        prev = "none" if pb == 0 else BIN_NAMES[pb - 1]
        t = ("no turn yet", "last turn left", "last turn right")[turn]
        return f"ITD mean here {BIN_NAMES[b]}, listens {listens}, before {prev}, {t}"


class OptionBI(OptionB):
    name = "BI"
    n_states = 1080

    def _index(self):
        return (bin_of(self._si / self._count) + 5 * self._listens + self._tail
                + 360 * ild_bin_of(self._sl / self._count, self.edge))

    def describe(self, s):
        return super().describe(s % 360) + ", " + ILD_BIN_NAMES[s // 360]


def make_state_builder(name, ild_edge_db):
    return {"B": OptionB, "BI": OptionBI}[name](ild_edge_db)
