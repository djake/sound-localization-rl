"""Tabular state builders: turn the history of readings and actions into one
integer state index. No learning rule lives here, so any hand-written algorithm
can reuse these.

Every builder has:
    name        short label
    n_states    size of the table an algorithm needs
    reset(obs_us)          -> state index for the first reading of an episode
    update(action, obs_us) -> state index after taking `action` and hearing `obs_us`
    describe(state)        -> readable text for one state index (for inspection)

Bins are the five of spec 4.4 (edges +/-40 and +/-260 microseconds).
"""
from .grid import TURN_LEFT, TURN_RIGHT, LISTEN

BIN_NAMES = ("far_right", "right", "center", "left", "far_left")
N_BINS = 5
CENTER_BIN = 2
CENTER_EDGE_US = 40.0
FAR_EDGE_US = 260.0


def bin_of(obs_us):
    """0 far right (o < -260), 1 right (-260 <= o < -40), 2 center (-40 <= o <= 40),
    3 left (40 < o <= 260), 4 far left (o > 260)."""
    if obs_us < -FAR_EDGE_US:
        return 0
    if obs_us < -CENTER_EDGE_US:
        return 1
    if obs_us <= CENTER_EDGE_US:
        return 2
    if obs_us <= FAR_EDGE_US:
        return 3
    return 4


class S0:
    """Bin of the current reading only. 5 states. Cannot remember anything."""
    name = "S0"
    n_states = N_BINS

    def reset(self, obs_us):
        return bin_of(obs_us)

    def update(self, action, obs_us):
        return bin_of(obs_us)

    def describe(self, s):
        return BIN_NAMES[s]


class S1:
    """Bin of the current reading plus one bit: have I turned yet? 10 states.
    index = bin + 5 * turned."""
    name = "S1"
    n_states = N_BINS * 2

    def __init__(self):
        self._turned = 0

    def reset(self, obs_us):
        self._turned = 0
        return bin_of(obs_us)

    def update(self, action, obs_us):
        if action == TURN_LEFT or action == TURN_RIGHT:
            self._turned = 1
        return bin_of(obs_us) + N_BINS * self._turned

    def describe(self, s):
        return f"{BIN_NAMES[s % N_BINS]}, {'turned' if s >= N_BINS else 'not turned yet'}"


class OptionA:
    """Spec 4.7 Option A: (bin of o_t, bin of o_{t-1} or none, previous action or none).
    5 x 6 x 4 = 120 states. Previous action is one of none / left / right / listen
    (declare ends the episode, so it is never a previous action).
    Only 80 of the 120 can occur: on the first step both "previous" slots are none,
    and afterwards neither is.
    index = bin + 5 * (prev_bin + 1 or 0) + 30 * (prev_action + 1 or 0)."""
    name = "A"
    n_states = N_BINS * (N_BINS + 1) * 4
    _PREV_ACTION_NAMES = ("no previous action", "after turn left", "after turn right", "after listen")

    def __init__(self):
        self._bin = 0

    def reset(self, obs_us):
        self._bin = bin_of(obs_us)
        return self._bin

    def update(self, action, obs_us):
        prev = self._bin
        self._bin = b = bin_of(obs_us)
        return b + N_BINS * (prev + 1) + 30 * (action + 1)

    def describe(self, s):
        b = s % N_BINS
        pb = (s // N_BINS) % (N_BINS + 1)
        pa = s // 30
        prev = "none" if pb == 0 else BIN_NAMES[pb - 1]
        return f"now {BIN_NAMES[b]}, before {prev}, {self._PREV_ACTION_NAMES[pa]}"


class OptionB:
    """Spec 4.7 Option B, the evidence summary:
      (bin of the mean reading at the current heading,
       number of listens at the current heading, capped at 3,
       bin of the mean reading at the previous heading, or none,
       last turn direction, or none).
    5 x 4 x 6 x 3 = 360 states, of which 220 can occur.

    Choices this pilot made where the spec is silent:
      - "At the current heading" means since the last turn. Coming back to a
        heading visited earlier starts a fresh mean.
      - The mean includes the reading heard on arriving, plus one per listen.
      - The listen count is capped at 3 but the mean keeps using every reading.
      - "Mean at the previous heading" is the final mean before the last turn.
    index = bin + 5 * listens + 20 * (prev_bin + 1 or 0) + 120 * (0 none, 1 left, 2 right)."""
    name = "B"
    n_states = N_BINS * 4 * (N_BINS + 1) * 3
    LISTEN_CAP = 3

    def __init__(self):
        self._sum = 0.0
        self._count = 0
        self._listens = 0
        self._tail = 0  # 20 * prev slot + 120 * turn slot

    def reset(self, obs_us):
        self._sum = obs_us
        self._count = 1
        self._listens = 0
        self._tail = 0
        return bin_of(obs_us)

    def update(self, action, obs_us):
        if action == LISTEN:
            self._sum += obs_us
            self._count += 1
            if self._listens < self.LISTEN_CAP:
                self._listens += 1
        else:  # a turn
            prev_bin = bin_of(self._sum / self._count)
            self._tail = 20 * (prev_bin + 1) + 120 * (1 if action == TURN_LEFT else 2)
            self._sum = obs_us
            self._count = 1
            self._listens = 0
        return bin_of(self._sum / self._count) + N_BINS * self._listens + self._tail

    def describe(self, s):
        b = s % N_BINS
        listens = (s // N_BINS) % 4
        pb = (s // 20) % (N_BINS + 1)
        turn = s // 120
        prev = "none" if pb == 0 else BIN_NAMES[pb - 1]
        t = ("no turn yet", "last turn left", "last turn right")[turn]
        return f"mean here {BIN_NAMES[b]}, listens here {listens}, mean before {prev}, {t}"


STATE_BUILDERS = {"S0": S0, "S1": S1, "A": OptionA, "B": OptionB}


def make_state_builder(name):
    return STATE_BUILDERS[name]()
