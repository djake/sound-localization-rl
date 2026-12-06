"""One episode, run and logged (spec harness.md §3).

run_episode drives the loop in soundloc/agents/agent.py and returns an EpisodeLog: a summary of
the episode and, when asked, its full step-by-step trajectory. The hidden values (room, heading,
source) come from the environment's hidden_state() and are only logged, never shown to the agent.

write_episode_logs saves a list of logs in the evaluation file format of spec interfaces.md §5.
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from soundloc import grid
from soundloc.agents.agent import Agent
from soundloc.environment import Action, Reading, RoomName, Split
from soundloc.sound_environment import SoundEnvironment

# error_steps for an episode that ended without declaring.
NOT_DECLARED = -1
# The arrays in an evaluation file with one entry per episode. The file also holds the step-by-step
# arrays for some episodes, and the room names.
EPISODE_ARRAYS = (
    "episode_idx", "room", "start_dir", "first_obs_itd_us", "first_obs_ild_db", "n_actions", "n_turns",
    "n_listens", "turned_before_declare", "declared", "error_steps", "episode_return", "oracle_return",
)


@dataclass
class Trajectory:
    """Step by step. Entry 0 is the start; entry t is just after action t."""
    heading_idx: list[int] = field(default_factory=list)
    # The table's reading before noise (hidden), and what the agent was given. None where no
    # reading was taken: after declaring, or at a timeout.
    raw_readings: list[Reading | None] = field(default_factory=list)
    observed_readings: list[Reading | None] = field(default_factory=list)
    # Entry 0 has no action.
    actions: list[Action | None] = field(default_factory=list)


@dataclass(frozen=True)
class EpisodeLog:
    episode_idx: int
    room: RoomName
    # The source's direction relative to the nose at the start (0 ahead, 20 behind).
    start_direction_idx: int
    first_reading: Reading
    n_actions: int
    n_turns: int
    n_listens: int
    declared: bool
    # Grid steps between the declared heading and the source, the short way round, or
    # NOT_DECLARED.
    error_steps: int
    episode_return: float
    # The best possible return for this start: turn straight to the source, then declare.
    oracle_return: float
    trajectory: Trajectory | None = None

    @property
    def turned_before_declare(self) -> bool:
        return self.declared and self.n_turns > 0


def run_episode(
    agent: Agent,
    sound_environment: SoundEnvironment,
    split: Split,
    episode_idx: int,
    *,
    greedy: bool,
    room: RoomName | None,
    record_trajectory: bool,
) -> EpisodeLog:
    """room is named only for Split.TEST; for training and validation it is None and the
    environment draws the room. record_trajectory keeps the step-by-step trajectory as well as
    the summary."""
    reading = sound_environment.reset(split, episode_idx, room=room)
    start = sound_environment.hidden_state()
    agent.begin_episode(reading, greedy=greedy)

    trajectory = None
    if record_trajectory:
        trajectory = Trajectory([start.heading_idx], [start.last_raw_reading], [reading], [None])

    first_reading = reading
    n_turns, n_listens, episode_return = 0, 0, 0.0
    action, is_terminal = None, False
    while not is_terminal:
        action = agent.act()
        reading, reward, is_terminal = sound_environment.step(action)
        agent.observe(reward, reading, is_terminal)
        episode_return += reward
        if action in (Action.TURN_LEFT, Action.TURN_RIGHT):
            n_turns += 1
        elif action == Action.LISTEN:
            n_listens += 1
        if trajectory is not None:
            after = sound_environment.hidden_state()
            trajectory.heading_idx.append(after.heading_idx)
            trajectory.raw_readings.append(None if reading is None else after.last_raw_reading)
            trajectory.observed_readings.append(reading)
            trajectory.actions.append(action)

    end = sound_environment.hidden_state()
    declared = action == Action.DECLARE
    settings = sound_environment.settings
    steps_to_source = grid.error_steps(start.heading_idx, start.source_idx)
    return EpisodeLog(
        episode_idx=episode_idx,
        room=start.room,
        start_direction_idx=grid.relative_idx(source_idx=start.source_idx, heading_idx=start.heading_idx),
        first_reading=first_reading,
        n_actions=end.actions_taken,
        n_turns=n_turns,
        n_listens=n_listens,
        declared=declared,
        error_steps=grid.error_steps(end.heading_idx, end.source_idx) if declared else NOT_DECLARED,
        episode_return=episode_return,
        oracle_return=settings.declare_scale - settings.step_cost * (steps_to_source + 1),
        trajectory=trajectory,
    )


def write_episode_logs(path: Path, logs: list[EpisodeLog], *, room_names: list[RoomName], step_limit: int) -> None:
    """Save logs in the evaluation file format (spec interfaces.md §5). Rooms are saved as indices
    into room_names, which is saved with them. Trajectories are saved for the logs that have one."""
    # Typed Any so that numpy's type hints accept them as keyword arguments to savez.
    arrays: dict[str, Any] = {
        "episode_idx": np.array([log.episode_idx for log in logs], np.int32),
        "room": np.array([room_names.index(log.room) for log in logs], np.int8),
        "start_dir": np.array([log.start_direction_idx for log in logs], np.int8),
        "first_obs_itd_us": np.array([log.first_reading[0] for log in logs], np.float32),
        "first_obs_ild_db": np.array([log.first_reading[1] for log in logs], np.float32),
        "n_actions": np.array([log.n_actions for log in logs], np.int8),
        "n_turns": np.array([log.n_turns for log in logs], np.int8),
        "n_listens": np.array([log.n_listens for log in logs], np.int8),
        "turned_before_declare": np.array([log.turned_before_declare for log in logs], bool),
        "declared": np.array([log.declared for log in logs], bool),
        "error_steps": np.array([log.error_steps for log in logs], np.int8),
        "episode_return": np.array([log.episode_return for log in logs], np.float32),
        "oracle_return": np.array([log.oracle_return for log in logs], np.float32),
    }
    assert tuple(arrays) == EPISODE_ARRAYS
    with_trajectory = [log for log in logs if log.trajectory is not None]
    arrays |= _trajectory_arrays(with_trajectory, n_columns=step_limit + 1)
    arrays["room_names_json"] = json.dumps(room_names)
    np.savez(path, **arrays)


def _trajectory_arrays(logs: list[EpisodeLog], *, n_columns: int) -> dict[str, np.ndarray]:
    """Per-step arrays, one row per episode. Unused columns are −1 for integers and NaN for
    floats."""
    shape = (len(logs), n_columns)
    arrays = {
        "traj_episode_idx": np.array([log.episode_idx for log in logs], np.int32),
        "heading_idx": np.full(shape, -1, np.int8),
        "reading_itd_us": np.full(shape, np.nan, np.float32),
        "reading_ild_db": np.full(shape, np.nan, np.float32),
        "obs_itd_us": np.full(shape, np.nan, np.float32),
        "obs_ild_db": np.full(shape, np.nan, np.float32),
        "action": np.full(shape, -1, np.int8),
    }
    for row, log in enumerate(logs):
        trajectory = log.trajectory
        assert trajectory is not None
        for t in range(len(trajectory.heading_idx)):
            arrays["heading_idx"][row, t] = trajectory.heading_idx[t]
            raw, observed, action = trajectory.raw_readings[t], trajectory.observed_readings[t], trajectory.actions[t]
            arrays["reading_itd_us"][row, t], arrays["reading_ild_db"][row, t] = raw if raw is not None else (math.nan, math.nan)
            arrays["obs_itd_us"][row, t], arrays["obs_ild_db"][row, t] = observed if observed is not None else (math.nan, math.nan)
            arrays["action"][row, t] = -1 if action is None else action
    return arrays
