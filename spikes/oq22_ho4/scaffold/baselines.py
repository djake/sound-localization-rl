"""Hand-written rules on readings obs = (itd_us, ild_db). Same agent interface as learners.

ITD-only rules (definitions and tie-breaks exactly as spikes/room_recheck/rules.py, which
reproduced the homework): a reading is centered when |ITD| <= 40 us (edges included);
not centered -> turn toward its sign (> 0 left); check rules never declare before the first
turn, and a centered reading before then turns toward its sign (exactly 0 -> left);
check + k gathers k readings (the centered one counts, k - 1 listens, no early stop) every
time a reading looks centered, then decides on the mean and starts afresh.

Both-cues rule (new, BothCuesRule), with ILD center edge E dB:
  side_ITD = +1 if ITD > 40, -1 if ITD < -40, else 0
  side_ILD = +1 if ILD > E,  -1 if ILD < -E,  else 0
  side     = side_ILD if side_ILD != 0 else side_ITD
     (agreement -> that side; ITD centered but ILD off-center -> ILD breaks the tie;
      opposite signs -> ILD wins; ILD centered -> ITD decides)
  side != 0          -> turn toward side (counts as a turn)
  side == 0 (both centered):
      already turned -> declare
      not yet turned -> turn toward the sign of ILD (if ILD == 0: sign of ITD; both 0: left)
  k > 1: when a reading has side == 0, gather k readings (k - 1 listens) and apply the
  same logic to the means of ITD and ILD, exactly like check + k.
"""
from .agent_api import Agent
from .grid import TURN_LEFT, TURN_RIGHT, LISTEN, DECLARE

C_US = 40.0


class NoMemoryRule(Agent):
    name = "no_memory"

    def begin_episode(self, obs, greedy):
        self._o = obs

    def act(self):
        o = self._o[0]
        if abs(o) <= C_US:
            return DECLARE
        return TURN_LEFT if o > 0 else TURN_RIGHT

    def observe(self, reward, obs, done):
        self._o = obs


class _GatherRule(Agent):
    """Shared machinery for check + k and both-cues + k."""

    def __init__(self, k=1):
        self.k = k

    def side(self, itd, ild):
        raise NotImplementedError

    def first_turn(self, itd, ild):
        raise NotImplementedError

    def begin_episode(self, obs, greedy):
        self._turned = False
        self._buf = []
        self._o = obs

    def act(self):
        itd, ild = self._o
        if not self._buf:
            sd = self.side(itd, ild)
            if sd != 0:
                self._turned = True
                return TURN_LEFT if sd > 0 else TURN_RIGHT
        self._buf.append(self._o)
        if len(self._buf) < self.k:
            return LISTEN
        mi = sum(b[0] for b in self._buf) / len(self._buf)
        ml = sum(b[1] for b in self._buf) / len(self._buf)
        self._buf = []
        sd = self.side(mi, ml)
        if sd == 0:
            if self._turned:
                return DECLARE
            self._turned = True
            return self.first_turn(mi, ml)
        self._turned = True
        return TURN_LEFT if sd > 0 else TURN_RIGHT

    def observe(self, reward, obs, done):
        self._o = obs


class CheckRule(_GatherRule):
    def __init__(self, k=1):
        super().__init__(k)
        self.name = "check" if k == 1 else f"check_k{k}"

    def side(self, itd, ild):
        return 0 if abs(itd) <= C_US else (1 if itd > 0 else -1)

    def first_turn(self, itd, ild):
        return TURN_LEFT if itd >= 0 else TURN_RIGHT


class BothCuesRule(_GatherRule):
    def __init__(self, ild_edge_db, k=1):
        super().__init__(k)
        self.e = ild_edge_db
        self.name = "both_cues" if k == 1 else f"both_cues_k{k}"

    def side(self, itd, ild):
        if ild > self.e:
            return 1
        if ild < -self.e:
            return -1
        return 0 if abs(itd) <= C_US else (1 if itd > 0 else -1)

    def first_turn(self, itd, ild):
        if ild != 0:
            return TURN_LEFT if ild > 0 else TURN_RIGHT
        return TURN_LEFT if itd >= 0 else TURN_RIGHT


class RandomRule(Agent):
    name = "random"

    def __init__(self, rng):
        self._rng = rng
        self._buf, self._i = [], 0

    def begin_episode(self, obs, greedy):
        pass

    def act(self):
        if self._i >= len(self._buf):
            self._buf, self._i = self._rng.integers(0, 4, 4096).tolist(), 0
        self._i += 1
        return self._buf[self._i - 1]

    def observe(self, reward, obs, done):
        pass


class DeclareNowRule(Agent):
    name = "declare_now"

    def begin_episode(self, obs, greedy):
        pass

    def act(self):
        return DECLARE

    def observe(self, reward, obs, done):
        pass


class OracleRule(Agent):
    """Reads the hidden state through the env (the only rule allowed to). Turns the short
    way; directly behind -> left."""
    name = "oracle"

    def __init__(self, env):
        self.env = env

    def begin_episode(self, obs, greedy):
        pass

    def act(self):
        h = self.env.hidden_state()
        s = (h["source_idx"] - h["heading_idx"]) % self.env.n
        if s == 0:
            return DECLARE
        return TURN_LEFT if s <= self.env.n // 2 else TURN_RIGHT

    def observe(self, reward, obs, done):
        pass


class BothCuesTiebreakRule(BothCuesRule):
    """Variant added after the first run (both-cues timed out at high noise because it
    declares only when BOTH cues read centered). Here ILD only breaks ties:
      ITD centered                    -> centered (declare if turned; else first turn by ILD sign)
      ITD off-center, ILD agrees or is centered -> ITD side
      ITD and ILD off-center with opposite signs -> ILD side
    k > 1 gathers when ITD reads centered, then applies the same logic to the means."""

    def __init__(self, ild_edge_db, k=1):
        super().__init__(ild_edge_db, k)
        self.name = "both_tiebreak" if k == 1 else f"both_tiebreak_k{k}"

    def side(self, itd, ild):
        if abs(itd) <= C_US:
            return 0
        s_t = 1 if itd > 0 else -1
        s_l = 1 if ild > self.e else (-1 if ild < -self.e else 0)
        return s_l if s_l == -s_t else s_t
