"""Hand-written rules (spec.md section 4.9). Each rule sees only the reading o_t, except the oracle.

Every rule has reset() (called at the start of each episode) and act(obs_us, hidden) -> action code.
`hidden` is the environment's hidden state; only the oracle reads it.

Tie-breaks chosen in this spike (the spec does not state them):
  * A reading (or mean) is "centered" when |value| <= 40 us, edges included.
  * Not centered: value > 0 -> turn left, value < 0 -> turn right.
  * Centered but not allowed to declare yet (check rules, before the first turn):
    turn toward the sign of the value; exactly 0 -> turn left.
  * "k readings" counts the reading that looked centered, so check + k makes k - 1 listens,
    always all of them (no early stop), then decides on the mean of the k readings.
    It gathers every time a reading looks centered, including before the first turn.
  * Oracle: source directly behind -> turns left.
"""
import numpy as np

from soundloc import grid
from soundloc.seeding import agent_rng

LEFT, RIGHT, LISTEN, DECLARE = grid.TURN_LEFT, grid.TURN_RIGHT, grid.LISTEN, grid.DECLARE
CENTER_US = 40.0


class RandomRule:
    name = "random"

    def __init__(self, seed=7):
        self.rng = agent_rng(seed)
        self.buf, self.i = [], 0

    def reset(self):
        pass

    def act(self, obs_us, hidden=None):
        if self.i >= len(self.buf):
            self.buf, self.i = self.rng.integers(0, 4, size=4096).tolist(), 0
        self.i += 1
        return self.buf[self.i - 1]


class DeclareNow:
    name = "declare_now"

    def reset(self):
        pass

    def act(self, obs_us, hidden=None):
        return DECLARE


class Oracle:
    name = "oracle"

    def reset(self):
        pass

    def act(self, obs_us, hidden):
        s = grid.signed_steps(hidden.source_idx, hidden.heading_idx)
        if s == 0:
            return DECLARE
        return LEFT if s > 0 else RIGHT


class NoMemory:
    name = "no_memory"

    def reset(self):
        pass

    def act(self, obs_us, hidden=None):
        if abs(obs_us) <= CENTER_US:
            return DECLARE
        return LEFT if obs_us > 0 else RIGHT


class Check:
    """Check (k = 1) and check + k readings (k > 1).

    variant "always" (the main one): gathers k readings whenever a reading looks centered.
    variant "after_turn" (sensitivity only): before the first turn a centered reading leads
    straight to a turn, with no gathering, since a declaration is not allowed yet anyway.
    """

    def __init__(self, k=1, variant="always"):
        self.k = k
        self.variant = variant
        self.name = "check" if k == 1 else f"check_k{k}"
        if variant != "always":
            self.name += f"_{variant}"

    def reset(self):
        self.turned = False
        self.buf = []

    def act(self, obs_us, hidden=None):
        if not self.buf:
            if abs(obs_us) > CENTER_US:
                self.turned = True
                return LEFT if obs_us > 0 else RIGHT
            if self.variant == "after_turn" and not self.turned:
                self.turned = True
                return LEFT if obs_us >= 0 else RIGHT
        self.buf.append(obs_us)
        if len(self.buf) < self.k:
            return LISTEN
        m = sum(self.buf) / len(self.buf)
        self.buf = []
        if abs(m) <= CENTER_US:
            if self.turned:
                return DECLARE
            self.turned = True
            return LEFT if m >= 0 else RIGHT
        self.turned = True
        return LEFT if m > 0 else RIGHT


def make_rules():
    return [RandomRule(), DeclareNow(), Oracle(), NoMemory(), Check(1), Check(2), Check(4),
            Check(2, "after_turn"), Check(4, "after_turn")]


RULE_NAMES = [r.name for r in make_rules()]


def run_episode(env, rule, split, episode_idx):
    """Runs one episode through the public interface. Returns (n_actions, n_listens, error_steps, return).

    error_steps is -1 when the step limit was reached without a declaration.
    """
    obs = env.reset(split, episode_idx)
    rule.reset()
    n_listens, ret = 0, 0.0
    while True:
        a = rule.act(obs, env.hidden_state())
        obs, r, done = env.step(a)
        ret += r
        if a == LISTEN:
            n_listens += 1
        if done:
            break
    h = env.hidden_state()
    err = grid.error_steps(h.source_idx, h.heading_idx) if a == DECLARE else -1
    return h.t, n_listens, err, ret
