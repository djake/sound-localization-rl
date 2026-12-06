"""Every random number an episode uses, decided before the episode starts.

The environment's randomness for an episode depends only on (seed, split, episode number). It is
all drawn up front, from a generator of its own, so nothing the agent does can change it: two
agents that take the same actions get the same readings, and every agent faces the same episodes
(spec R5). The agent's own randomness (exploration) comes from a separate generator.

The recipe is fixed exactly (spec grid_and_seeding.md §2), including the order of the draws, so
every implementation produces the same numbers as the spikes did. NumPy only promises the same
numbers on the same NumPy version, which is why uv.lock pins it.
"""
from dataclasses import dataclass

import numpy as np

from soundloc.grid import N_DIRECTIONS
from soundloc.environment import DirectionIdx, Split

# Keeps the episode streams apart from the agent stream, which uses SPAWN_KEY_AGENT.
SPAWN_KEY_EPISODES = 0
SPAWN_KEY_AGENT = 1
# Each split gets its own sequence of episodes.
SPLIT_ID = {Split.TRAIN: 0, Split.VALIDATION: 1, Split.TEST: 2}


@dataclass(frozen=True)
class EpisodeDraws:
    """The random numbers for one episode. The arrays have one entry per reading: entry 0 is the
    initial reading, and entry t the reading after the t-th action."""
    # The starting heading.
    start_heading_idx: DirectionIdx
    # The source's position, used only in training. Validation and test place the source by
    # episode number instead, so their starting directions are balanced (spec §4.8).
    training_source_idx: DirectionIdx
    # In [0, 1). Chooses which stored burst the table returns at each step.
    burst_choice: np.typing.NDArray[np.float64]
    # Standard normal. Scaled by σ_ITD, and by σ_ILD, to give the internal noise at each step.
    itd_noise: np.typing.NDArray[np.float64]
    ild_noise: np.typing.NDArray[np.float64]
    # The training room, as an index into the run's list of training rooms. Used only in training.
    training_room_idx: int


def episode_draws(*, seed: int, split: Split, episode_idx: int, step_limit: int, n_rooms: int) -> EpisodeDraws:
    """The random numbers for one episode, the same every time for the same arguments.

    seed is the run's seed for training episodes, and the shared evaluation seed for validation
    and test episodes.
    """
    seed_sequence = np.random.SeedSequence(entropy=seed, spawn_key=(SPAWN_KEY_EPISODES, SPLIT_ID[split], episode_idx))
    rng = np.random.Generator(np.random.PCG64(seed_sequence))

    # The order matters: the ILD noise and the room were added after the first four draws, and
    # coming last leaves the first four exactly as they were in the earlier spikes.
    start_heading_idx = int(rng.integers(0, N_DIRECTIONS))
    training_source_idx = int(rng.integers(0, N_DIRECTIONS))
    burst_choice = rng.random(step_limit + 1)
    itd_noise = rng.standard_normal(step_limit + 1)
    ild_noise = rng.standard_normal(step_limit + 1)
    training_room_idx = int(rng.integers(0, n_rooms))

    return EpisodeDraws(
        start_heading_idx=start_heading_idx,
        training_source_idx=training_source_idx,
        burst_choice=burst_choice,
        itd_noise=itd_noise,
        ild_noise=ild_noise,
        training_room_idx=training_room_idx,
    )


def agent_rng(seed: int) -> np.random.Generator:
    """The agent's own random numbers (exploration, tie-breaking), kept apart from the episodes'."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=seed, spawn_key=(SPAWN_KEY_AGENT,))))
