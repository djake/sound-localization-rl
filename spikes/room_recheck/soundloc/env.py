"""Environment (spec/components/environment.md). numpy, grid and seeding only; no pyroomacoustics."""
import math
from collections import namedtuple

from . import grid
from .itd import formula_itd_us
from .seeding import episode_draws

HiddenState = namedtuple("HiddenState", "heading_idx source_idx reading_us t")
ENV_KEYS = ("sigma_us", "step_limit", "declare_scale", "step_cost", "train_start_rule")


class FormulaFrontEnd:
    """Returns (b/c) sin(phi) for the cell and ignores u (OQ20)."""

    def __init__(self, mic_spacing_m=0.18, speed_of_sound_m_s=343.0, n_directions=40):
        self.n = n_directions
        self.mic_spacing_m = mic_spacing_m
        self.speed_of_sound_m_s = speed_of_sound_m_s

    def reading_us(self, heading_idx, source_idx, u):
        return formula_itd_us(source_idx, heading_idx, self.mic_spacing_m, self.speed_of_sound_m_s, n=self.n)


class SoundEnv:
    def __init__(self, front_end, env_config, seed, eval_seed, n_directions=40):
        for key in env_config:
            if key not in ENV_KEYS:
                raise ValueError(f"unknown env setting '{key}'")
        for key in ENV_KEYS:
            if key not in env_config:
                raise ValueError(f"missing env setting '{key}'")
        self.sigma_us = float(env_config["sigma_us"])
        self.step_limit = env_config["step_limit"]
        self.declare_scale = float(env_config["declare_scale"])
        self.step_cost = float(env_config["step_cost"])
        self.train_start_rule = env_config["train_start_rule"]
        if not self.sigma_us >= 0:
            raise ValueError("sigma_us must be >= 0")
        if not (isinstance(self.step_limit, int) and self.step_limit >= 1):
            raise ValueError("step_limit must be an integer >= 1")
        if not self.declare_scale > 0:
            raise ValueError("declare_scale must be > 0")
        if not self.step_cost >= 0:
            raise ValueError("step_cost must be >= 0")
        if self.train_start_rule != "uniform":
            raise ValueError("train_start_rule: only 'uniform' is defined")
        if n_directions <= 0 or n_directions % 2:
            raise ValueError("n_directions must be a positive even integer")
        self.front_end = front_end
        self.seed = seed
        self.eval_seed = eval_seed
        self.n = n_directions
        self._active = False
        self._heading = self._source = self._reading = None
        self._t = 0
        self._draws = None

    def _read(self):
        t = self._t
        self._reading = self.front_end.reading_us(self._heading, self._source, self._draws.u[t])
        return self._reading + self.sigma_us * float(self._draws.z[t])

    def reset(self, split, episode_idx):
        s = self.seed if split == "train" else self.eval_seed
        d = episode_draws(s, split, episode_idx, self.step_limit, n=self.n)
        self._draws = d
        self._heading = d.a
        if split == "train":
            self._source = d.b
        else:  # "val" and "test": balanced starts, starting direction = episode_idx mod n
            self._source = grid.wrap_idx(d.a + episode_idx % self.n, n=self.n)
        self._t = 0
        self._active = True
        return self._read()

    def step(self, action):
        if action not in (0, 1, 2, 3):
            raise ValueError(f"action must be 0, 1, 2 or 3, got {action!r}")
        if not self._active:
            raise RuntimeError("step() called before reset() or after the episode ended")
        self._t += 1
        if action == grid.DECLARE:
            err = grid.error_rad(self._source, self._heading, n=self.n)
            self._active = False
            return None, self.declare_scale * (1.0 - err / math.pi) - self.step_cost, True
        self._heading = grid.apply_action(self._heading, action, n=self.n)
        if self._t == self.step_limit:
            self._active = False
            return None, -self.step_cost, True
        return self._read(), -self.step_cost, False

    def hidden_state(self):
        return HiddenState(self._heading, self._source, self._reading, self._t)
