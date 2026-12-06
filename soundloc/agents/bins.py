"""Sorting readings into bins: which side of the nose each cue says the source is on.

The learners' state builder and the hand-written rules both use these bins, and both take them
from the experiment, so every agent in an experiment draws the lines in the same place (spec
§4.4).
"""
from dataclasses import dataclass
from enum import IntEnum

from soundloc.environment import IldDb, ItdUs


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


@dataclass(frozen=True)
class Bins:
    """The bin edges. A reading exactly on an edge falls in the bin nearer the center.

    The defaults are the spec's (§4.4). ITD's center edge is about half the ITD change from one
    turn (86 µs); its far edge separates sources to the side from those nearly ahead or behind.
    The ILD edge is derived by the same rule, half of ILD's one-turn change (2.08 dB), rounded.
    """
    itd_center_edge_us: float = 40.0
    itd_far_edge_us: float = 260.0
    ild_edge_db: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.itd_center_edge_us < self.itd_far_edge_us:
            raise ValueError(
                f"need 0 < itd_center_edge_us < itd_far_edge_us, got {self.itd_center_edge_us} and {self.itd_far_edge_us}"
            )
        if self.ild_edge_db <= 0:
            raise ValueError(f"ild_edge_db must be positive, got {self.ild_edge_db}")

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
