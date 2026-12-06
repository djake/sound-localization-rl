"""Schedules for the learning rate and the exploration rate (spec §4.10)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class LinearSchedule:
    """A value that moves in a straight line from start to end over the first `steps` steps,
    then stays at end.

    For the tabular agents a step is one training episode begun, so evaluation episodes, which
    don't advance the schedules, can't change what is learned.
    """
    start: float
    end: float
    steps: int

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"steps must be at least 1, got {self.steps}")

    def value(self, step: int) -> float:
        if step < 0:
            raise ValueError(f"step must be at least 0, got {step}")
        fraction_done = min(step / self.steps, 1.0)
        return self.start + (self.end - self.start) * fraction_done
