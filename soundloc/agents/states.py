"""The tabular agents' state: a summary of what the agent has heard, as one table index.

The agent never knows where its head points, so its state is built from the readings and its own
actions. This is "Option B + ILD" (spec §4.7, D34, D51). It remembers:

- the ITD bin of the mean ITD at the current heading,
- how many times it has listened at the current heading, capped at 3,
- the ITD bin of the final mean at the previous heading (none before the first turn),
- which way it last turned (none before the first turn),
- the ILD bin of the mean ILD at the current heading.

"At the current heading" means since the last turn. The reading heard on arriving counts toward
both means but is not a listen, and the means keep using every reading after the listen count
reaches its cap.

Readings are sorted into bins by the edges in the agent's settings (spec §4.4), so each experiment
sets how many bins there are. Only the positive edges are listed, and each also applies on the
negative side: edges 40 and 260 make five bins, split at −260, −40, 40 and 260. A value exactly on
an edge falls in the bin nearer the center. Bins are numbered from 0, the furthest right.
"""
from dataclasses import dataclass

from soundloc.environment import Action, Reading

# An index into the agent's Q table, 0 … n_states − 1.
type StateIdx = int

MAX_LISTENS = 3
N_LISTEN_COUNTS = MAX_LISTENS + 1
# No turn yet, turned left, turned right.
N_LAST_TURNS = 3


@dataclass(frozen=True)
class BinEdges:
    """How one cue is sorted into bins."""
    # The positive edges, smallest first.
    edges: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.edges or self.edges[0] <= 0 or any(b <= a for a, b in zip(self.edges, self.edges[1:])):
            raise ValueError(f"edges must be positive and increasing, got {self.edges}")

    @property
    def n_bins(self) -> int:
        return 2 * len(self.edges) + 1

    @property
    def center(self) -> int:
        return len(self.edges)

    def bin(self, value: float) -> int:
        n_edges_passed = sum(abs(value) > edge for edge in self.edges)
        return self.center + n_edges_passed if value > 0 else self.center - n_edges_passed

    def describe(self, bin_number: int) -> str:
        """"center", or the side and how many edges out, e.g. "left 1"."""
        if bin_number == self.center:
            return "center"
        return f"{'left' if bin_number > self.center else 'right'} {abs(bin_number - self.center)}"


@dataclass(frozen=True)
class StateParts:
    """The five parts of a state, before they are packed into one index."""
    itd_bin: int
    listens: int
    # Both none before the first turn, and both set after it.
    previous_itd_bin: int | None
    last_turn: Action | None
    ild_bin: int

    def __post_init__(self) -> None:
        if not 0 <= self.listens <= MAX_LISTENS:
            raise ValueError(f"listens must be in 0 … {MAX_LISTENS}, got {self.listens}")
        if (self.previous_itd_bin is None) != (self.last_turn is None):
            raise ValueError("previous_itd_bin and last_turn must both be set or both be None")
        if self.last_turn not in (None, Action.TURN_LEFT, Action.TURN_RIGHT):
            raise ValueError(f"last_turn must be a turn, got {self.last_turn!r}")


class StateBuilder:
    """Turns an episode's readings and actions into state indices.

    Call reset with the first reading, then update after every action except declare (which ends
    the episode, so there is no next state).
    """

    def __init__(
        self, *, itd_bin_edges_us: tuple[float, ...], ild_bin_edges_db: tuple[float, ...], previous_itd_bin_edges_us: tuple[float, ...],
    ) -> None:
        self.itd_bins = BinEdges(itd_bin_edges_us)
        self.ild_bins = BinEdges(ild_bin_edges_db)
        self.previous_itd_bins = BinEdges(previous_itd_bin_edges_us)
        # The previous bin can also be none. This leaves room for combinations that can't occur (a
        # previous bin without a turn, or the reverse): with E1's edges, 660 of 1,080 can.
        self.n_previous = self.previous_itd_bins.n_bins + 1
        self.n_states = self.itd_bins.n_bins * N_LISTEN_COUNTS * self.n_previous * N_LAST_TURNS * self.ild_bins.n_bins
        # What has been heard at the current heading.
        self.itd_sum = 0.0
        self.ild_sum = 0.0
        self.n_readings = 0
        self.listens = 0
        # What happened at the previous heading.
        self.previous_itd_bin: int | None = None
        self.last_turn: Action | None = None

    def reset(self, reading: Reading) -> StateIdx:
        self.previous_itd_bin = None
        self.last_turn = None
        self._start_heading(reading)
        return self.index(self.parts())

    def update(self, action: Action, reading: Reading) -> StateIdx:
        match action:
            case Action.LISTEN:
                self._add(reading)
                self.listens = min(self.listens + 1, MAX_LISTENS)
            case Action.TURN_LEFT | Action.TURN_RIGHT:
                # Remember where the evidence pointed just before turning, then start afresh.
                self.previous_itd_bin = self.previous_itd_bins.bin(self.itd_sum / self.n_readings)
                self.last_turn = action
                self._start_heading(reading)
            case _:
                raise ValueError(f"update takes a turn or a listen, got {action!r}")
        return self.index(self.parts())

    def parts(self) -> StateParts:
        return StateParts(
            itd_bin=self.itd_bins.bin(self.itd_sum / self.n_readings),
            listens=self.listens,
            previous_itd_bin=self.previous_itd_bin,
            last_turn=self.last_turn,
            ild_bin=self.ild_bins.bin(self.ild_sum / self.n_readings),
        )

    def index(self, parts: StateParts) -> StateIdx:
        """Counts up through the ITD bin fastest, then the listens, the previous bin, the last
        turn, and the ILD bin. With E1's edges this is itd + 5 · listens + 20 · previous +
        120 · turn + 360 · ild, as in the spikes, so their Q tables can be compared with ours
        (learning_agents.md §4)."""
        if parts.previous_itd_bin is None:
            previous, turn = 0, 0
        else:
            previous, turn = parts.previous_itd_bin + 1, 1 if parts.last_turn == Action.TURN_LEFT else 2
        index = parts.ild_bin
        index = index * N_LAST_TURNS + turn
        index = index * self.n_previous + previous
        index = index * N_LISTEN_COUNTS + parts.listens
        return index * self.itd_bins.n_bins + parts.itd_bin

    def parts_of(self, state_idx: StateIdx) -> StateParts:
        """The parts of a state index. Raises ValueError for an index that can't occur."""
        if not 0 <= state_idx < self.n_states:
            raise ValueError(f"state_idx must be in 0 … {self.n_states - 1}, got {state_idx}")
        rest, itd_bin = divmod(state_idx, self.itd_bins.n_bins)
        rest, listens = divmod(rest, N_LISTEN_COUNTS)
        rest, previous = divmod(rest, self.n_previous)
        ild_bin, turn = divmod(rest, N_LAST_TURNS)
        if (previous == 0) != (turn == 0):
            raise ValueError(f"state {state_idx} can't occur")
        if turn == 0:
            return StateParts(itd_bin, listens, None, None, ild_bin)
        return StateParts(itd_bin, listens, previous - 1, Action.TURN_LEFT if turn == 1 else Action.TURN_RIGHT, ild_bin)

    def describe(self, state_idx: StateIdx) -> str:
        """Readable text, for logs and for reading Q tables."""
        parts = self.parts_of(state_idx)
        text = f"ITD {self.itd_bins.describe(parts.itd_bin)}, ILD {self.ild_bins.describe(parts.ild_bin)}, {parts.listens} listens"
        if parts.previous_itd_bin is None:
            return text + ", no turn yet"
        turn = "left" if parts.last_turn == Action.TURN_LEFT else "right"
        return text + f", turned {turn} from ITD {self.previous_itd_bins.describe(parts.previous_itd_bin)}"

    def _start_heading(self, reading: Reading) -> None:
        """Arriving at a heading: its reading counts toward the means, but isn't a listen."""
        self.itd_sum = 0.0
        self.ild_sum = 0.0
        self.n_readings = 0
        self.listens = 0
        self._add(reading)

    def _add(self, reading: Reading) -> None:
        itd_us, ild_db = reading
        self.itd_sum += itd_us
        self.ild_sum += ild_db
        self.n_readings += 1
