"""Random streams, written from spec/components/grid_and_seeding.md section 2.

All of an episode's environment randomness is drawn up front from a generator
that depends only on (seed, split, episode number). The agent's randomness comes
from a separate generator.
"""
from collections import namedtuple

import numpy as np

SPLIT_ID = {"train": 0, "val": 1, "test": 2}

EpisodeDraws = namedtuple("EpisodeDraws", ["a", "b", "u", "z"])


def episode_draws(seed, split, episode_idx, step_limit, n=40):
    """The exact recipe from the component file. Keeps no state."""
    ss = np.random.SeedSequence(entropy=seed, spawn_key=(0, SPLIT_ID[split], episode_idx))
    rng = np.random.Generator(np.random.PCG64(ss))
    a = int(rng.integers(0, n))
    b = int(rng.integers(0, n))
    u = rng.random(step_limit + 1)
    z = rng.standard_normal(step_limit + 1)
    return EpisodeDraws(a, b, u, z)


def agent_rng(seed):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=seed, spawn_key=(1,))))
