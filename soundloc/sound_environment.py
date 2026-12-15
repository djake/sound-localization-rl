"""The environment: a head that turns to find a sound, one episode at a time.

SoundEnvironment implements the Environment protocol in soundloc/environment.py. It keeps the
hidden state (the room, the head's heading, the source's position), asks the room's acoustic
front end for a raw reading after each action, adds the internal noise, and works out the reward
(spec §4.4–§4.6).

SoundEnvironmentSpec describes an environment completely (rooms, settings, evaluation seed), and
builds one for a given training seed. It reads the rooms from the committed tables.

FormulaFrontEnd is a stand-in for the room tables, for fast unit tests only (spec §4.11, D39).
"""
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from soundloc import grid
from soundloc.environment import (
    AcousticFrontEnd, Action, DirectionIdx, HiddenState, Reading, RoomName, Split, StepResult,
)
from soundloc.seeding import EpisodeDraws, episode_draws
from soundloc.table import load_named_table


@dataclass(frozen=True)
class SoundEnvironmentSettings:
    """The environment's settings. The values are set in spec §4.4 and §4.6; experiments write
    them out in full (e.g. soundloc/experiments/e1.py)."""
    # σ_ITD, the standard deviation of the internal noise added to each ITD reading.
    sigma_us: float
    # ρ: σ_ILD = ρ · σ_ITD, so one dial sets the noise on both cues.
    ild_noise_ratio_db_per_us: float
    # The most actions in one episode.
    step_limit: int
    # The reward for declaring while facing the source exactly.
    declare_scale: float
    # Whether declaring at a wrong heading earns part of declare_scale, falling linearly to 0 facing
    # directly away. If not, only declaring while facing the source exactly earns anything.
    partial_credit: bool
    # The cost of every action, declare included.
    step_cost: float

    def __post_init__(self) -> None:
        if self.sigma_us < 0:
            raise ValueError(f"sigma_us must be at least 0, got {self.sigma_us}")
        if self.ild_noise_ratio_db_per_us < 0:
            raise ValueError(f"ild_noise_ratio_db_per_us must be at least 0, got {self.ild_noise_ratio_db_per_us}")
        if self.step_limit < 1:
            raise ValueError(f"step_limit must be at least 1, got {self.step_limit}")
        if self.declare_scale <= 0:
            raise ValueError(f"declare_scale must be positive, got {self.declare_scale}")
        if self.step_cost < 0:
            raise ValueError(f"step_cost must be at least 0, got {self.step_cost}")

    @property
    def sigma_ild_db(self) -> float:
        return self.ild_noise_ratio_db_per_us * self.sigma_us


class FormulaFrontEnd:
    """Readings from a formula instead of a room table. For unit tests only (D39).

    ITD is the textbook value for two bare microphones, (b / c) · sin φ, where b is their spacing
    and c the speed of sound. A real head has no simple formula for ILD, so this one is made up:
    10 · sin φ dB, which at least has the right sign and shape. There is one reading per heading
    and source, so burst_choice is ignored.
    """

    def __init__(self, mic_spacing_m: float = 0.18, speed_of_sound_m_s: float = 343.0) -> None:
        self.mic_spacing_m = mic_spacing_m
        self.speed_of_sound_m_s = speed_of_sound_m_s

    def reading(self, *, heading_idx: DirectionIdx, source_idx: DirectionIdx, burst_choice: float) -> Reading:
        phi = grid.relative_angle_rad(source_idx=source_idx, heading_idx=heading_idx)
        itd_us = self.mic_spacing_m / self.speed_of_sound_m_s * math.sin(phi) * 1e6
        ild_db = 10 * math.sin(phi)
        return (itd_us, ild_db)


def _as_action(action: object) -> Action:
    """The action as an Action, or a ValueError.

    Python treats True as 1 and 1.0 == 1, so either would silently pass for "turn right".
    Only real integers are accepted.
    """
    if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
        raise ValueError(f"action must be an integer from 0 to 3, got {action!r}")
    if not 0 <= action <= 3:
        raise ValueError(f"action must be an integer from 0 to 3, got {action!r}")
    return Action(int(action))


class SoundEnvironment:
    """See the module docstring. Rooms are given as {room name: front end}.

    The order of training_rooms numbers the rooms, and the random room draw picks by that number,
    so the same rooms in a different order give different episodes.
    """

    def __init__(
        self,
        training_rooms: Mapping[RoomName, AcousticFrontEnd],
        settings: SoundEnvironmentSettings,
        seed: int,
        eval_seed: int,
        test_rooms: Mapping[RoomName, AcousticFrontEnd],
    ) -> None:
        if not training_rooms:
            raise ValueError("at least one training room is needed")
        self.training_rooms = training_rooms
        self.training_room_names = list(training_rooms)
        self.test_rooms = test_rooms
        self.settings = settings
        # Training episodes come from the run's own seed. Validation and test episodes come from
        # a seed shared by every run, so every run is scored on exactly the same episodes.
        self.seed = seed
        self.eval_seed = eval_seed

        # The current episode, set by reset.
        self.room: RoomName | None = None
        self.front_end: AcousticFrontEnd | None = None
        self.heading_idx: DirectionIdx = 0
        self.source_idx: DirectionIdx = 0
        self.draws: EpisodeDraws | None = None
        self.actions_taken = 0
        self.last_raw_reading: Reading = (0.0, 0.0)
        self.is_over = True

    def reset(self, split: Split, episode_idx: int, room: RoomName | None = None) -> Reading:
        split = Split(split)
        if (split == Split.TEST) != (room is not None):
            raise ValueError("a room must be named for Split.TEST, and only for Split.TEST")

        seed = self.seed if split == Split.TRAIN else self.eval_seed
        draws = episode_draws(
            seed=seed, split=split, episode_idx=episode_idx, step_limit=self.settings.step_limit,
            n_rooms=len(self.training_room_names),
        )
        heading_idx = draws.start_heading_idx

        match split:
            case Split.TRAIN:
                room = self.training_room_names[draws.training_room_idx]
                front_end = self.training_rooms[room]
            case Split.VALIDATION:
                # One room per block of n episodes, so the starts stay balanced within each room
                # (spec §4.8).
                block = episode_idx // grid.N_DIRECTIONS
                room = self.training_room_names[block % len(self.training_room_names)]
                front_end = self.training_rooms[room]
            case Split.TEST:
                assert room is not None
                if room not in self.test_rooms:
                    raise ValueError(f"{room!r} is not a test room")
                front_end = self.test_rooms[room]

        if split == Split.TRAIN:
            source_idx = draws.training_source_idx
        else:
            # Place the source so that episode k starts with the source k steps to the left of
            # the nose (mod 40): every block of 40 episodes covers every starting direction once.
            source_idx = grid.wrap_idx(heading_idx + episode_idx % grid.N_DIRECTIONS)

        return self._start(room=room, front_end=front_end, heading_idx=heading_idx, source_idx=source_idx, draws=draws)

    def _reset_to(self, *, heading_idx: DirectionIdx, source_idx: DirectionIdx, room: RoomName, draws: EpisodeDraws) -> Reading:
        """Start an episode in a chosen cell with given draws. For tests only, so they can reach
        every cell without searching for an episode number that starts there."""
        rooms = {**self.training_rooms, **self.test_rooms}
        if room not in rooms:
            raise ValueError(f"unknown room {room!r}")
        return self._start(room=room, front_end=rooms[room], heading_idx=heading_idx, source_idx=source_idx, draws=draws)

    def _start(self, *, room: RoomName, front_end: AcousticFrontEnd, heading_idx: DirectionIdx, source_idx: DirectionIdx, draws: EpisodeDraws) -> Reading:
        self.room = room
        self.front_end = front_end
        self.heading_idx = heading_idx
        self.source_idx = source_idx
        self.draws = draws
        self.actions_taken = 0
        self.is_over = False
        return self._take_reading()

    def step(self, action: Action) -> StepResult:
        action = _as_action(action)
        if self.draws is None:
            raise RuntimeError("step called before reset")
        if self.is_over:
            raise RuntimeError("step called after the episode ended; call reset")

        self.actions_taken += 1

        if action == Action.DECLARE:
            # Full reward facing the source. Otherwise, with partial credit, a share that falls
            # linearly to 0 facing directly away, and without it nothing (§4.6).
            error = grid.error_rad(self.source_idx, self.heading_idx)
            if self.settings.partial_credit:
                share = 1 - error / math.pi
            else:
                share = 1.0 if error == 0 else 0.0
            reward = self.settings.declare_scale * share - self.settings.step_cost
            self.is_over = True
            return (None, reward, True)

        self.heading_idx = grid.apply_action(self.heading_idx, action)
        reward = -self.settings.step_cost

        if self.actions_taken == self.settings.step_limit:
            # Out of actions: the episode ends with no declaration reward.
            self.is_over = True
            return (None, reward, True)

        # Every action except declare returns a reading, taken after any turn (spec §4.5).
        return (self._take_reading(), reward, False)

    def hidden_state(self) -> HiddenState:
        if self.room is None:
            raise RuntimeError("hidden_state called before reset")
        return HiddenState(
            room=self.room,
            heading_idx=self.heading_idx,
            source_idx=self.source_idx,
            last_raw_reading=self.last_raw_reading,
            actions_taken=self.actions_taken,
        )

    def _take_reading(self) -> Reading:
        """The reading at the current heading: the front end's raw reading plus internal noise.

        The episode's draws fix, for each step, which stored burst is read and how much noise is
        added, so the reading depends only on the episode, the step, and where the head is.
        """
        assert self.draws is not None and self.front_end is not None
        t = self.actions_taken
        raw_itd_us, raw_ild_db = self.front_end.reading(
            heading_idx=self.heading_idx, source_idx=self.source_idx, burst_choice=float(self.draws.burst_choice[t]),
        )
        self.last_raw_reading = (raw_itd_us, raw_ild_db)
        itd_us = raw_itd_us + self.settings.sigma_us * float(self.draws.itd_noise[t])
        ild_db = raw_ild_db + self.settings.sigma_ild_db * float(self.draws.ild_noise[t])
        return (float(itd_us), float(ild_db))


@dataclass(frozen=True)
class SoundEnvironmentSpec:
    """Everything that defines an environment except the training seed, which build() takes.

    Rooms are named by table id. The order of training_rooms numbers the rooms for the random
    room draw.
    """
    training_rooms: tuple[RoomName, ...]
    test_rooms: tuple[RoomName, ...]
    settings: SoundEnvironmentSettings
    # Validation and test episodes come from this seed, shared by every run, so every run is
    # scored on exactly the same episodes.
    eval_seed: int

    def __post_init__(self) -> None:
        if not self.training_rooms:
            raise ValueError("at least one training room is needed")
        if len(set(self.training_rooms)) != len(self.training_rooms):
            raise ValueError(f"training rooms must not repeat, got {self.training_rooms}")

    def build(self, seed: int) -> SoundEnvironment:
        return SoundEnvironment(
            training_rooms={room: load_named_table(room) for room in self.training_rooms},
            test_rooms={room: load_named_table(room) for room in self.test_rooms},
            settings=self.settings,
            seed=seed,
            eval_seed=self.eval_seed,
        )

    def __str__(self) -> str:
        # Used in figure subtitles.
        return f"{len(self.training_rooms)} training rooms, σ_ITD = {self.settings.sigma_us:g} µs"
