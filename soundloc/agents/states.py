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

Readings are sorted into bins by the edges in the agent's settings (spec §4.4). A reading exactly
on an edge falls in the bin nearer the center.
"""
from dataclasses import dataclass
from enum import IntEnum

from soundloc.environment import Action, IldDb, ItdUs, Reading

# An index into the agent's Q table, 0 … N_STATES − 1.
type StateIdx = int

class ItdBin(IntEnum):
    FAR_RIGHT = 0
    RIGHT = 1
    CENTER = 2
    LEFT = 3
    FAR_LEFT = 4


class IldBin(IntEnum):
    RIGHT = 0
    CENTER = 1
    LEFT = 2


MAX_LISTENS = 3
# 5 ITD bins × 4 listen counts × 18 tails (none, or 6 previous bins × 2 turns, with room for
# combinations that can't occur) × 3 ILD bins. Only 660 of these can occur.
N_STATES = 1080


@dataclass(frozen=True)
class StateParts:
    """The five parts of a state, before they are packed into one index."""
    itd_bin: ItdBin
    listens: int
    # Both none before the first turn, and both set after it.
    previous_itd_bin: ItdBin | None
    last_turn: Action | None
    ild_bin: IldBin

    def __post_init__(self) -> None:
        if not 0 <= self.listens <= MAX_LISTENS:
            raise ValueError(f"listens must be in 0 … {MAX_LISTENS}, got {self.listens}")
        if (self.previous_itd_bin is None) != (self.last_turn is None):
            raise ValueError("previous_itd_bin and last_turn must both be set or both be None")
        if self.last_turn not in (None, Action.TURN_LEFT, Action.TURN_RIGHT):
            raise ValueError(f"last_turn must be a turn, got {self.last_turn!r}")

    @property
    def index(self) -> StateIdx:
        """index = itd + 5 · listens + tail + 360 · ild, as in the spikes, so their Q tables
        can be compared with ours (learning_agents.md §4).

        tail is 0 before the first turn. After it, tail = 20 · (previous bin + 1) + 120 · d,
        where d is 1 after turning left and 2 after turning right.
        """
        if self.previous_itd_bin is None:
            tail = 0
        else:
            turn_number = 1 if self.last_turn == Action.TURN_LEFT else 2
            tail = 20 * (self.previous_itd_bin + 1) + 120 * turn_number
        return self.itd_bin + 5 * self.listens + tail + 360 * self.ild_bin

    @classmethod
    def from_index(cls, state_idx: StateIdx) -> "StateParts":
        """The parts of a state index. Raises ValueError for an index that can't occur."""
        if not 0 <= state_idx < N_STATES:
            raise ValueError(f"state_idx must be in 0 … {N_STATES - 1}, got {state_idx}")
        ild_bin, rest = divmod(state_idx, 360)
        tail_units, current = divmod(rest, 20)
        listens, itd_bin = divmod(current, 5)

        if tail_units == 0:
            return cls(ItdBin(itd_bin), listens, None, None, IldBin(ild_bin))
        # tail_units = (previous bin + 1) + 6 · d
        turn_number, previous_plus_one = divmod(tail_units, 6)
        if turn_number not in (1, 2) or previous_plus_one == 0:
            raise ValueError(f"state {state_idx} can't occur")
        last_turn = Action.TURN_LEFT if turn_number == 1 else Action.TURN_RIGHT
        return cls(ItdBin(itd_bin), listens, ItdBin(previous_plus_one - 1), last_turn, IldBin(ild_bin))

    def describe(self) -> str:
        """Readable text, for logs and for reading Q tables."""
        text = f"ITD {self.itd_bin.name.lower()}, ILD {self.ild_bin.name.lower()}, {self.listens} listens"
        if self.last_turn is None:
            return text + ", no turn yet"
        assert self.previous_itd_bin is not None
        turn = "left" if self.last_turn == Action.TURN_LEFT else "right"
        return text + f", turned {turn} from ITD {self.previous_itd_bin.name.lower()}"


class StateBuilder:
    """Turns an episode's readings and actions into state indices.

    Call reset with the first reading, then update after every action except declare (which ends
    the episode, so there is no next state).
    """

    n_states = N_STATES

    def __init__(self, *, itd_center_edge_us: float, itd_far_edge_us: float, ild_edge_db: float) -> None:
        if not 0 < itd_center_edge_us < itd_far_edge_us:
            raise ValueError(
                f"need 0 < itd_center_edge_us < itd_far_edge_us, got {itd_center_edge_us} and {itd_far_edge_us}"
            )
        if ild_edge_db <= 0:
            raise ValueError(f"ild_edge_db must be positive, got {ild_edge_db}")
        self.itd_center_edge_us = itd_center_edge_us
        self.itd_far_edge_us = itd_far_edge_us
        self.ild_edge_db = ild_edge_db
        # What has been heard at the current heading.
        self.itd_sum = 0.0
        self.ild_sum = 0.0
        self.n_readings = 0
        self.listens = 0
        # What happened at the previous heading.
        self.previous_itd_bin: ItdBin | None = None
        self.last_turn: Action | None = None

    def reset(self, reading: Reading) -> StateIdx:
        self.previous_itd_bin = None
        self.last_turn = None
        self._start_heading(reading)
        return self.parts().index

    def update(self, action: Action, reading: Reading) -> StateIdx:
        match action:
            case Action.LISTEN:
                self._add(reading)
                self.listens = min(self.listens + 1, MAX_LISTENS)
            case Action.TURN_LEFT | Action.TURN_RIGHT:
                # Remember where the evidence pointed just before turning, then start afresh.
                self.previous_itd_bin = self.itd_bin(self.itd_sum / self.n_readings)
                self.last_turn = action
                self._start_heading(reading)
            case _:
                raise ValueError(f"update takes a turn or a listen, got {action!r}")
        return self.parts().index

    def parts(self) -> StateParts:
        return StateParts(
            itd_bin=self.itd_bin(self.itd_sum / self.n_readings),
            listens=self.listens,
            previous_itd_bin=self.previous_itd_bin,
            last_turn=self.last_turn,
            ild_bin=self.ild_bin(self.ild_sum / self.n_readings),
        )

    def describe(self, state_idx: StateIdx) -> str:
        return StateParts.from_index(state_idx).describe()

    def itd_bin(self, itd_us: ItdUs) -> ItdBin:
        if itd_us < -self.itd_far_edge_us:
            return ItdBin.FAR_RIGHT
        if itd_us < -self.itd_center_edge_us:
            return ItdBin.RIGHT
        if itd_us <= self.itd_center_edge_us:
            return ItdBin.CENTER
        if itd_us <= self.itd_far_edge_us:
            return ItdBin.LEFT
        return ItdBin.FAR_LEFT

    def ild_bin(self, ild_db: IldDb) -> IldBin:
        if ild_db < -self.ild_edge_db:
            return IldBin.RIGHT
        if ild_db <= self.ild_edge_db:
            return IldBin.CENTER
        return IldBin.LEFT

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
