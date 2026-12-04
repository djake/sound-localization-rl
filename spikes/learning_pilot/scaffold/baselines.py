"""Hand-written reference rules (spec 4.9, FINDINGS.md). They implement the same
agent interface as the learners, which also exercises that interface.

None of them learns. The oracle is not here because it needs the hidden source
direction, which agents never get; see harness.oracle_returns.
"""
from .agent_api import Agent
from .grid import TURN_LEFT, TURN_RIGHT, LISTEN, DECLARE
from .states import CENTER_EDGE_US


class NoMemoryRule(Agent):
    """Turn toward the side the reading points to. Declare when |reading| <= 40 us."""
    name = "no_memory"

    def begin_episode(self, obs_us, greedy):
        self._obs = obs_us

    def act(self):
        o = self._obs
        if o > CENTER_EDGE_US:
            return TURN_LEFT
        if o < -CENTER_EDGE_US:
            return TURN_RIGHT
        return DECLARE

    def observe(self, reward, obs_us, done):
        self._obs = obs_us


class CheckRule(Agent):
    """As no memory, but never declares before it has turned at least once.

    With k > 1 ("check + k readings"): when the first reading at a heading looks
    centered, keep listening until there are k readings at that heading
    (k - 1 listens), then decide on their mean exactly as above.

    Choice made here (the spec does not say): when the reading is centered and
    the rule has not turned yet, it turns toward the sign of the reading
    (left if reading >= 0).
    """

    def __init__(self, k=1):
        self.k = k
        self.name = "check" if k == 1 else f"check_{k}_readings"

    def begin_episode(self, obs_us, greedy):
        self._turned = False
        self._sum = obs_us
        self._count = 1
        self._first_centered = abs(obs_us) <= CENTER_EDGE_US

    def act(self):
        self._last = self._choose()
        return self._last

    def _choose(self):
        if self._first_centered and self._count < self.k:
            return LISTEN
        m = self._sum / self._count
        if m > CENTER_EDGE_US:
            return TURN_LEFT
        if m < -CENTER_EDGE_US:
            return TURN_RIGHT
        if self._turned:
            return DECLARE
        return TURN_LEFT if m >= 0 else TURN_RIGHT

    def observe(self, reward, obs_us, done):
        if done:
            return
        if self._last == LISTEN:
            self._sum += obs_us
            self._count += 1
        else:
            self._turned = True
            self._sum = obs_us
            self._count = 1
            self._first_centered = abs(obs_us) <= CENTER_EDGE_US


class RandomRule(Agent):
    """Uniform over the four actions. Uses its own generator."""
    name = "random"

    def __init__(self, rng):
        self._rng = rng

    def begin_episode(self, obs_us, greedy):
        pass

    def act(self):
        return int(self._rng.integers(0, 4))

    def observe(self, reward, obs_us, done):
        pass


class DeclareNowRule(Agent):
    """Declares on the first step. For the 499 reference."""
    name = "declare_now"

    def begin_episode(self, obs_us, greedy):
        pass

    def act(self):
        return DECLARE

    def observe(self, reward, obs_us, done):
        pass


class ListenForeverRule(Agent):
    """Listens until the step limit. For the -50 reference."""
    name = "listen_forever"

    def begin_episode(self, obs_us, greedy):
        pass

    def act(self):
        return LISTEN

    def observe(self, reward, obs_us, done):
        pass
