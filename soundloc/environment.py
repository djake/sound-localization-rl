"""The interfaces between the agent, the environment, and the acoustics.

Three pieces talk to each other:

- The agent sees only readings and rewards. It is never told where the head points or where the
  source is (spec §4.4), so its state is something it builds for itself from the readings.
- The environment keeps that hidden state: the room, the head's heading, and the source's
  position. After every action except declare, it hands the agent one reading.
- An acoustic front end supplies the raw readings. The environment asks it what the ears would
  measure for a given heading and source. Whether the answer comes from a precomputed room table
  or from a formula (used only in unit tests) makes no difference to the environment.

This module only defines what those three pieces say to each other. The implementations live in
other modules.
"""
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Protocol

# Interaural time difference, in microseconds: how much later the sound reaches the right ear than
# the left. Positive when the source is on the left (spec §4.1).
type ItdUs = float
# Interaural level difference, in decibels: how much louder the sound is at the left ear than the
# right. Positive when the source is on the left.
type IldDb = float
# One reading: what the two ears report for one burst of sound. Always in this order (spec §5).
type Reading = tuple[ItdUs, IldDb]

type Reward = float
type IsTerminal = bool
# What the environment returns after each action. The reading is None once the episode is over.
type StepResult = tuple[Reading | None, Reward, IsTerminal]

# A direction, as an index into the 40 directions 9 degrees apart, counted counter-clockwise from
# the room's x axis. Headings and source positions share this grid (spec §4.2).
type DirectionIdx = int
# A room is named by its table's id, e.g. "t1__white50__kemar".
type RoomName = str


class Action(IntEnum):
    # Turning left is counter-clockwise, so it adds 1 to the heading index.
    TURN_LEFT = 0
    TURN_RIGHT = 1
    # Stay put and take a fresh reading.
    LISTEN = 2
    # Answer "the source is where I am facing". Ends the episode.
    DECLARE = 3


class Split(StrEnum):
    """Which set of episodes to draw from.

    Each split has its own fixed sequence of episodes, so every agent faces exactly the same ones
    (spec R3, R5). The string values are the names used in configs and output files.
    """
    TRAIN = "train"
    # Greedy checks during training, on the training rooms.
    VALIDATION = "val"
    # The final evaluation, run once for each room, with the room named.
    TEST = "test"


@dataclass(frozen=True)
class HiddenState:
    """What the environment knows and the agent must not. For logs and analysis only."""
    room: RoomName
    heading_idx: DirectionIdx
    source_idx: DirectionIdx
    # The last reading actually taken, before noise was added. It can be out of date: a final
    # turn, or a timeout, moves the head without taking a new reading.
    last_raw_reading: Reading
    actions_taken: int


class AcousticFrontEnd(Protocol):
    """Supplies the raw readings for one room, before the environment adds its noise."""

    def reading(self, *, heading_idx: DirectionIdx, source_idx: DirectionIdx, burst_choice: float) -> Reading:
        """What the ears measure with the head at heading_idx and the source at source_idx.

        The table stores many readings for each heading and source, one per burst of noise.
        burst_choice, in [0, 1), picks one of them, so the same burst_choice always gives the same
        reading. The environment supplies it from the episode's random draws.

        heading_idx and source_idx are keyword-only because swapping them would give a wrong but
        plausible reading, and nothing downstream would notice.
        """
        ...


class Environment(Protocol):
    """Turning a head to find a sound, one episode at a time.

    An episode's randomness (its room, starting heading, source position, and noise) depends
    only on its split and episode_idx. Two agents that reset to the same episode and take the
    same actions therefore receive the same readings (spec R5).
    """

    def reset(self, split: Split, episode_idx: int, room: RoomName | None = None) -> Reading:
        """Start an episode and return the reading at the starting heading.

        room is given only for Split.TEST, where each room is evaluated on its own. For training
        and validation the environment chooses the room from the episode's random draws.
        """
        ...

    def step(self, action: Action) -> StepResult:
        """Take one action and return the next reading, the reward, and whether the episode is
        over.

        Every action costs a step. Declaring also ends the episode and earns a reward: the most
        for facing the source, and less or nothing for any other heading. An episode that reaches the step limit
        ends without that reward (spec §4.6).
        """
        ...

    def hidden_state(self) -> HiddenState:
        """The room, heading, and source, for the harness's logs. Never passed to the agent."""
        ...
