"""Environment with a multi-room head-table front end. Each reading is (itd_us, ild_db).

Follows spec/components/environment.md, extended:
  * The front end holds several room tables. A run is given a list of room names.
    Training: the episode's room is rooms[draws.room] (uniform, from the environment
    stream). Validation and test: the room is rooms[(episode_idx // n) % len(rooms)], so
    every block of n = 40 episodes (one per starting direction) is in one room and the
    rooms take turns block by block. Starting directions stay balanced within every room.
  * Readings: k = floor(u[t] * K) picks one stored (ITD, ILD) pair, measured on the same
    burst; then o_itd = itd + sigma_itd_us * z[t] and o_ild = ild + sigma_ild_db * z_ild[t].
Sign convention (spec 4.1): ITD > 0 and ILD > 0 when the source is on the LEFT.
"""
import math

import numpy as np

from . import grid
from .seeding import episode_draws


class TableFrontEnd:
    """tables: dict name -> (itd_us (40,40,K), ild_db (40,40,K))."""

    def __init__(self, tables):
        self.names = list(tables)
        self.itd = {n: np.asarray(t[0], dtype=np.float64) for n, t in tables.items()}
        self.ild = {n: np.asarray(t[1], dtype=np.float64) for n, t in tables.items()}
        ks = {v.shape[-1] for v in self.itd.values()}
        assert len(ks) == 1
        self.K = ks.pop()

    def reading(self, room, heading_idx, source_idx, u):
        k = int(u * self.K)
        return self.itd[room][heading_idx, source_idx, k], self.ild[room][heading_idx, source_idx, k]


class SoundEnv:
    def __init__(self, front_end, rooms, *, sigma_itd_us, sigma_ild_db, seed, eval_seed,
                 step_limit=50, declare_scale=1000.0, step_cost=1.0, n_directions=40):
        if sigma_itd_us < 0 or sigma_ild_db < 0:
            raise ValueError("noise must be >= 0")
        for r in rooms:
            if r not in front_end.itd:
                raise ValueError(f"unknown room {r!r}")
        self.fe = front_end
        self.rooms = list(rooms)
        self.n = n_directions
        self.seed, self.eval_seed = seed, eval_seed
        self.s_itd, self.s_ild = float(sigma_itd_us), float(sigma_ild_db)
        self.step_limit = step_limit
        self.step_cost = float(step_cost)
        self._declare_reward = [declare_scale * (1.0 - d * 2 * math.pi / n_directions / math.pi) - step_cost
                                for d in range(n_directions // 2 + 1)]
        self._active = False
        self.room = None

    def reset(self, split, episode_idx):
        s = self.seed if split == "train" else self.eval_seed
        d = episode_draws(s, split, episode_idx, self.step_limit, self.n, len(self.rooms))
        self._heading = d.a
        if split == "train":
            self._source = d.b
            self.room = self.rooms[d.room]
        else:
            self._source = (d.a + episode_idx % self.n) % self.n
            self.room = self.rooms[(episode_idx // self.n) % len(self.rooms)]
        self._itd_tab = self.fe.itd[self.room]
        self._ild_tab = self.fe.ild[self.room]
        self._k = (d.u * self.fe.K).astype(np.int64).tolist()
        self._z = (d.z * self.s_itd).tolist()
        self._zl = (d.z_ild * self.s_ild).tolist()
        self._t = 0
        self._active = True
        return self._read()

    def step(self, action):
        if action not in (0, 1, 2, 3):
            raise ValueError(f"bad action {action!r}")
        if not self._active:
            raise RuntimeError("step() before reset() or after the end")
        self._t += 1
        if action == 3:
            self._active = False
            d = abs(((self._source - self._heading + self.n // 2) % self.n) - self.n // 2)
            return None, self._declare_reward[d], True
        if action == 0:
            self._heading = (self._heading + 1) % self.n
        elif action == 1:
            self._heading = (self._heading - 1) % self.n
        if self._t == self.step_limit:
            self._active = False
            return None, -self.step_cost, True
        return self._read(), -self.step_cost, False

    def _read(self):
        t, h, s, k = self._t, self._heading, self._source, self._k[self._t]
        self._raw = (self._itd_tab[h, s, k], self._ild_tab[h, s, k])
        return (self._raw[0] + self._z[t], self._raw[1] + self._zl[t])

    def hidden_state(self):
        return {"heading_idx": self._heading, "source_idx": self._source, "room": self.room,
                "raw": self._raw, "t": self._t}
