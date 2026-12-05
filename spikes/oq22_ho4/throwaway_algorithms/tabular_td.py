"""THROWAWAY, AI-WRITTEN. Copied unchanged from spikes/learning_pilot/throwaway_algorithms. See README.md.

Tabular Q-learning and SARSA with epsilon-greedy exploration and gamma = 1.
Implements scaffold.agent_api.Agent and takes its tabular state from a
scaffold.states builder, so the learning rule and the state are separate.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scaffold.agent_api import Agent  # noqa: E402

N_ACTIONS = 4


class TabularTD(Agent):
    """rule = "q" (Q-learning) or "sarsa".

    Step size and exploration rate each move in a straight line from *_start to
    *_end over the first `decay_episodes` training episodes, then stay at *_end.
    Set start == end for a constant.
    """

    def __init__(self, state_builder, rule, rng, *, alpha_start, alpha_end,
                 eps_start, eps_end, decay_episodes, q_init):
        if rule not in ("q", "sarsa"):
            raise ValueError(rule)
        self.sb = state_builder
        self.rule = rule
        self._is_q = rule == "q"
        self.rng = rng
        self.alpha_start, self.alpha_end = alpha_start, alpha_end
        self.eps_start, self.eps_end = eps_start, eps_end
        self.decay_episodes = max(1, decay_episodes)
        self.Q = [[float(q_init)] * N_ACTIONS for _ in range(state_builder.n_states)]
        self.N = [[0] * N_ACTIONS for _ in range(state_builder.n_states)]
        self._ep = 0
        self._alpha = alpha_start
        self._eps = eps_start
        self._buf = []
        self._buf_i = 0
        self._greedy = False
        self._s = 0
        self._a = 0
        self._a_next = None

    # -- agent-side randomness, drawn in blocks from the agent's own generator --
    def _uniform(self):
        i = self._buf_i
        if i >= len(self._buf):
            self._buf = self.rng.random(4096).tolist()
            i = 0
        self._buf_i = i + 1
        return self._buf[i]

    def _explore_action(self, s):
        if self._uniform() < self._eps:
            return int(self._uniform() * N_ACTIONS)
        q = self.Q[s]
        m = max(q)
        if q.count(m) == 1:
            return q.index(m)
        ties = [a for a in range(N_ACTIONS) if q[a] == m]
        return ties[int(self._uniform() * len(ties))]

    # -- the agent interface --
    def begin_episode(self, obs_us, greedy):
        self._greedy = greedy
        self._s = self.sb.reset(obs_us)
        self._a_next = None
        if not greedy:
            f = min(1.0, self._ep / self.decay_episodes)
            self._alpha = self.alpha_start + (self.alpha_end - self.alpha_start) * f
            self._eps = self.eps_start + (self.eps_end - self.eps_start) * f
            self._ep += 1

    def act(self):
        if self._greedy:
            q = self.Q[self._s]
            a = q.index(max(q))          # ties: lowest action code, no randomness
        elif self._a_next is not None:
            a = self._a_next             # SARSA already chose it in observe()
        else:
            a = self._explore_action(self._s)
        self._a = a
        return a

    def observe(self, reward, obs_us, done):
        if self._greedy:
            if not done:
                self._s = self.sb.update(self._a, obs_us)
            return
        s, a = self._s, self._a
        if done:
            target = reward              # declared or timed out: nothing follows
        else:
            s2 = self.sb.update(a, obs_us)
            if self._is_q:
                target = reward + max(self.Q[s2])
            else:
                a2 = self._explore_action(s2)
                self._a_next = a2
                target = reward + self.Q[s2][a2]
            self._s = s2
        q = self.Q[s]
        q[a] += self._alpha * (target - q[a])
        self.N[s][a] += 1

    def policy_table(self):
        return {"Q": [[round(v, 3) for v in row] for row in self.Q], "N": self.N}
