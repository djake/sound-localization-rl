"""A finer state for tabular agents: the same things to remember as E1's state (states.py), in
evenly spaced bins whose number the experiment chooses (spec learning_agents.md §4, D63).

Nothing here says which readings count as "centered". The bins only divide the range evenly, and
the agent learns from its rewards which of them are worth declaring in.

It remembers:

- the bin of the mean ITD at the current heading,
- the bin of the mean ILD at the current heading,
- how many times it has listened at the current heading, up to max_listens,
- the bin of the final mean ITD at the previous heading, and which way it turned from there
  (neither before the first turn).

"At the current heading" means since the last turn. The reading heard on arriving counts toward
both means but is not a listen. The agent may listen more than max_listens times: the means keep
using every reading, and only the count stops.
"""
from dataclasses import dataclass

from soundloc.agents.states import StateIdx
from soundloc.environment import Action, Reading


def even_bin(value: float, *, n_bins: int, limit: float) -> int:
    """Which of n_bins equal bins spanning -limit to limit the value falls in, 0 … n_bins − 1.
    Values beyond the limits go in the outermost bins."""
    bin_width = 2 * limit / n_bins
    return min(max(int((value + limit) // bin_width), 0), n_bins - 1)


@dataclass(frozen=True)
class EvenBinsState:
    """How finely the agent perceives its mean readings, and how many listens it can count."""
    n_itd_bins: int
    # The ITD bins, for the current and the previous heading, span -itd_limit_us to itd_limit_us.
    itd_limit_us: float
    n_ild_bins: int
    ild_limit_db: float
    # The previous heading has its own, coarser bins: it is there mainly to tell front from back,
    # and every extra bin multiplies the size of the table.
    n_previous_itd_bins: int
    max_listens: int

    def __post_init__(self) -> None:
        for name in ("n_itd_bins", "n_ild_bins", "n_previous_itd_bins"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        for name in ("itd_limit_us", "ild_limit_db"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.max_listens < 0:
            raise ValueError(f"max_listens must be at least 0, got {self.max_listens}")

    @property
    def n_histories(self) -> int:
        """What can have come before this heading: no turn yet, or one of two turns from a heading
        whose mean was in one of the previous-ITD bins."""
        return 1 + 2 * self.n_previous_itd_bins

    @property
    def n_states(self) -> int:
        return self.n_itd_bins * self.n_ild_bins * (self.max_listens + 1) * self.n_histories


class EvenBinsStateBuilder:
    """Turns an episode's readings and actions into state indices, used like StateBuilder: reset
    with the first reading, then update after every action except declare."""

    def __init__(self, settings: EvenBinsState) -> None:
        self.settings = settings
        self.n_states = settings.n_states
        # What has been heard at the current heading.
        self.itd_sum = 0.0
        self.ild_sum = 0.0
        self.n_readings = 0
        self.listens = 0
        # What came before this heading: 0 before the first turn, then 1 … n_histories − 1.
        self.history = 0

    def reset(self, reading: Reading) -> StateIdx:
        self.history = 0
        self._start_heading(reading)
        return self.index()

    def update(self, action: Action, reading: Reading) -> StateIdx:
        match action:
            case Action.LISTEN:
                self._add(reading)
                self.listens = min(self.listens + 1, self.settings.max_listens)
            case Action.TURN_LEFT | Action.TURN_RIGHT:
                # Remember where the evidence pointed just before turning, then start afresh.
                n_bins = self.settings.n_previous_itd_bins
                previous_itd_bin = even_bin(self.mean_itd_us, n_bins=n_bins, limit=self.settings.itd_limit_us)
                turned_right = action == Action.TURN_RIGHT
                self.history = 1 + previous_itd_bin + (n_bins if turned_right else 0)
                self._start_heading(reading)
            case _:
                raise ValueError(f"update takes a turn or a listen, got {action!r}")
        return self.index()

    @property
    def mean_itd_us(self) -> float:
        return self.itd_sum / self.n_readings

    @property
    def mean_ild_db(self) -> float:
        return self.ild_sum / self.n_readings

    def index(self) -> StateIdx:
        """The parts packed into one index, 0 … n_states − 1. Every index can occur."""
        settings = self.settings
        itd_bin = even_bin(self.mean_itd_us, n_bins=settings.n_itd_bins, limit=settings.itd_limit_us)
        ild_bin = even_bin(self.mean_ild_db, n_bins=settings.n_ild_bins, limit=settings.ild_limit_db)
        index = self.history
        index = index * (settings.max_listens + 1) + self.listens
        index = index * settings.n_ild_bins + ild_bin
        return index * settings.n_itd_bins + itd_bin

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
