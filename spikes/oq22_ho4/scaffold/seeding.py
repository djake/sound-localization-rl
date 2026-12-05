"""Random streams: the recipe of spec/components/grid_and_seeding.md section 2, extended
for several training rooms and a second (ILD) noise channel.

Extension (this pilot's choice, see RESULTS.md "Seeding extension"):
  the generator is built exactly as in the spec, and a, b, u, z are drawn first and in the
  same order, so they are bit-identical to the spec recipe. Two draws are APPENDED:
      z_ild = rng.standard_normal(step_limit + 1)   # ILD internal noise, independent of z
      room  = int(rng.integers(0, n_rooms))         # training-room index, drawn last
  z_ild is drawn before room so that it does not depend on how many rooms there are.
"""
from collections import namedtuple

import numpy as np

SPLIT_ID = {"train": 0, "val": 1, "test": 2}

EpisodeDraws = namedtuple("EpisodeDraws", ["a", "b", "u", "z", "z_ild", "room"])


def episode_draws(seed, split, episode_idx, step_limit, n=40, n_rooms=1):
    ss = np.random.SeedSequence(entropy=seed, spawn_key=(0, SPLIT_ID[split], episode_idx))
    rng = np.random.Generator(np.random.PCG64(ss))
    a = int(rng.integers(0, n))
    b = int(rng.integers(0, n))
    u = rng.random(step_limit + 1)
    z = rng.standard_normal(step_limit + 1)
    z_ild = rng.standard_normal(step_limit + 1)
    room = int(rng.integers(0, n_rooms))
    return EpisodeDraws(a, b, u, z, z_ild, room)


def agent_rng(seed):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=seed, spawn_key=(1,))))
