"""The environment, written from spec/components/environment.md, with the formula
front end only.

Sign convention (spec 4.1): ITD = t_right - t_left in microseconds, positive when
the source is on the listener's LEFT.
"""
import math
from dataclasses import dataclass

from . import grid
from .seeding import episode_draws

MIC_SPACING_M = 0.18
SPEED_OF_SOUND_M_S = 343.0


@dataclass(frozen=True)
class EnvConfig:
    """The [env] section of the run config (interfaces.md section 2)."""
    sigma_us: float = 20.0
    step_limit: int = 50
    declare_scale: float = 1000.0
    step_cost: float = 1.0
    train_start_rule: str = "uniform"

    def __post_init__(self):
        if not (self.sigma_us >= 0):
            raise ValueError(f"sigma_us must be >= 0, got {self.sigma_us!r}")
        if not (isinstance(self.step_limit, int) and self.step_limit >= 1):
            raise ValueError(f"step_limit must be an integer >= 1, got {self.step_limit!r}")
        if not (self.declare_scale > 0):
            raise ValueError(f"declare_scale must be > 0, got {self.declare_scale!r}")
        if not (self.step_cost >= 0):
            raise ValueError(f"step_cost must be >= 0, got {self.step_cost!r}")
        if self.train_start_rule != "uniform":
            raise ValueError(f"unknown train_start_rule {self.train_start_rule!r}")


def formula_itd_us(heading_idx, source_idx, *, n=grid.N_DIRECTIONS,
                   mic_spacing_m=MIC_SPACING_M, speed_of_sound_m_s=SPEED_OF_SOUND_M_S):
    """tau(phi) = (b/c) sin(phi), in microseconds. Positive when the source is left."""
    phi = grid.relative_angle_rad(source_idx, heading_idx, n=n)
    return (mic_spacing_m / speed_of_sound_m_s) * math.sin(phi) * 1e6


class FormulaFrontEnd:
    """Acoustic front end that returns the formula for the cell and ignores u."""

    def __init__(self, n_directions=grid.N_DIRECTIONS, mic_spacing_m=MIC_SPACING_M,
                 speed_of_sound_m_s=SPEED_OF_SOUND_M_S):
        self.n = n_directions
        # Echo-free ITD depends only on the relative direction, so one row is enough.
        self._by_rel = [
            formula_itd_us(0, rel, n=n_directions, mic_spacing_m=mic_spacing_m,
                           speed_of_sound_m_s=speed_of_sound_m_s)
            for rel in range(n_directions)
        ]

    def reading_us(self, heading_idx, source_idx, u):
        return self._by_rel[(source_idx - heading_idx) % self.n]


class SoundEnv:
    """One episode at a time. Returns only (reading, reward, done) to the agent."""

    def __init__(self, front_end, env_config, seed, eval_seed, n_directions=grid.N_DIRECTIONS):
        if not isinstance(env_config, EnvConfig):
            env_config = EnvConfig(**dict(env_config))
        grid._check_n(n_directions)
        self.front_end = front_end
        self.cfg = env_config
        self.seed = seed
        self.eval_seed = eval_seed
        self.n = n_directions
        self._sigma = float(env_config.sigma_us)
        self._step_limit = env_config.step_limit
        self._step_cost = float(env_config.step_cost)
        # Declaration reward by error in grid steps (0 .. n/2), step cost included.
        self._declare_reward = [
            env_config.declare_scale * (1.0 - grid.error_rad(0, d, n=n_directions) / math.pi)
            - self._step_cost
            for d in range(n_directions // 2 + 1)
        ]
        self._active = False
        self._heading = None
        self._source = None
        self._t = 0
        self._u = None
        self._z = None
        self._raw = None

    # ------------------------------------------------------------------
    def reset(self, split, episode_idx):
        s = self.seed if split == "train" else self.eval_seed
        draws = episode_draws(s, split, episode_idx, self._step_limit, self.n)
        if split == "train":
            self._heading = draws.a
            self._source = draws.b
        else:
            # Balanced starts: the starting direction is episode_idx mod n.
            self._heading = draws.a
            self._source = grid.wrap_idx(draws.a + episode_idx % self.n, n=self.n)
        self._u = draws.u.tolist()
        self._z = draws.z.tolist()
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
            self._active = False
            d = grid.error_steps(self._source, self._heading, n=self.n)
            return None, self._declare_reward[d], True
        self._heading = grid.apply_action(self._heading, action, n=self.n)
        if self._t == self._step_limit:
            self._active = False
            return None, -self._step_cost, True
        return self._read(), -self._step_cost, False

    def _read(self):
        t = self._t
        self._raw = self.front_end.reading_us(self._heading, self._source, self._u[t])
        return self._raw + self._sigma * self._z[t]

    def hidden_state(self):
        """For the harness's logs only. Never pass this to an agent."""
        return {"heading_idx": self._heading, "source_idx": self._source,
                "reading_us": self._raw, "t": self._t}
