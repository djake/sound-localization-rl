"""Random streams (spec/components/grid_and_seeding.md section 2). Recipe copied exactly."""
from dataclasses import dataclass

import numpy as np

SPLIT_ID = {"train": 0, "val": 1, "test": 2}


@dataclass(frozen=True)
class EpisodeDraws:
    a: int
    b: int
    u: np.ndarray
    z: np.ndarray


def episode_draws(seed, split, episode_idx, step_limit, n=40):
    if split not in SPLIT_ID:
        raise ValueError(f"unknown split {split!r}")
    ss = np.random.SeedSequence(entropy=seed, spawn_key=(0, SPLIT_ID[split], episode_idx))
    rng = np.random.Generator(np.random.PCG64(ss))
    a = int(rng.integers(0, n))
    b = int(rng.integers(0, n))
    u = rng.random(step_limit + 1)
    z = rng.standard_normal(step_limit + 1)
    return EpisodeDraws(a, b, u, z)


def agent_rng(seed):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=seed, spawn_key=(1,))))
