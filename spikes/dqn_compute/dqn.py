"""Throwaway DQN agent for the compute spike. numpy only, no new dependencies.

Not project code: it exists to measure how fast a DQN runs on our environment. It follows the
project's agent interface (soundloc/agents/agent.py), so the real harness drives it exactly as it
drives SARSA.

The design is standard DQN (Mnih et al. 2015), kept small:
- Inputs: the same history the SARSA state keeps (Option B + ILD), but as numbers, not bins, and
  with no cap on the listen count. 6 inputs.
- Network: 6 → hidden → hidden → 4 Q values, ReLU, trained with Adam on a Huber loss.
- Replay buffer, minibatches drawn uniformly, a target network copied every few thousand steps.
- Rewards divided by 1000, so Q values are about 1 instead of about 1000 (standard practice; it
  doesn't change the best policy). γ = 1 by default, as for SARSA; the learning test found that
  DQN's values diverge at γ = 1 (RESULTS.md, part 2), so γ is a setting.
- ε falls linearly over training episodes, like the tabular agents' schedule.
- A timeout ends the episode with no next state, as the spec does for SARSA (§4.6).
"""
from dataclasses import dataclass

import numpy as np

from soundloc.agents.schedules import LinearSchedule
from soundloc.environment import Action, IsTerminal, Reading, Reward
from soundloc.seeding import agent_rng

N_ACTIONS = len(Action)
N_FEATURES = 6
# Rough scales so every input is about −1 … 1.
ITD_SCALE_US = 300.0
ILD_SCALE_DB = 10.0
LISTEN_SCALE = 5.0


class FeatureBuilder:
    """The SARSA state's five parts as numbers:

    0 mean ITD at the current heading / 300 µs
    1 mean ILD at the current heading / 10 dB
    2 listens at the current heading / 5 (no cap)
    3 final mean ITD at the previous heading / 300 µs (0 before the first turn)
    4 1 if the last turn was left
    5 1 if the last turn was right   (4 and 5 both 0 before the first turn)
    """

    def reset(self, reading: Reading) -> np.ndarray:
        self.previous_itd: float | None = None
        self.last_turn: Action | None = None
        self._start_heading(reading)
        return self.features()

    def update(self, action: Action, reading: Reading) -> np.ndarray:
        if action == Action.LISTEN:
            self._add(reading)
            self.listens += 1
        elif action in (Action.TURN_LEFT, Action.TURN_RIGHT):
            self.previous_itd = self.itd_sum / self.n_readings
            self.last_turn = action
            self._start_heading(reading)
        else:
            raise ValueError(f"update takes a turn or a listen, got {action!r}")
        return self.features()

    def features(self) -> np.ndarray:
        f = np.zeros(N_FEATURES)
        f[0] = self.itd_sum / self.n_readings / ITD_SCALE_US
        f[1] = self.ild_sum / self.n_readings / ILD_SCALE_DB
        f[2] = self.listens / LISTEN_SCALE
        if self.previous_itd is not None:
            f[3] = self.previous_itd / ITD_SCALE_US
            f[4 if self.last_turn == Action.TURN_LEFT else 5] = 1.0
        return f

    def _start_heading(self, reading: Reading) -> None:
        self.itd_sum = 0.0
        self.ild_sum = 0.0
        self.n_readings = 0
        self.listens = 0
        self._add(reading)

    def _add(self, reading: Reading) -> None:
        self.itd_sum += reading[0]
        self.ild_sum += reading[1]
        self.n_readings += 1


class Mlp:
    """inputs → hidden → hidden → outputs, ReLU between layers. Parameters in a flat list so Adam
    and the target copy can treat them alike."""

    def __init__(self, sizes: list[int], rng: np.random.Generator) -> None:
        self.params: list[np.ndarray] = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            # He initialisation for ReLU layers.
            self.params.append(rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_out)))
            self.params.append(np.zeros(n_out))

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        n_layers = len(self.params) // 2
        for i in range(n_layers):
            h = h @ self.params[2 * i] + self.params[2 * i + 1]
            if i < n_layers - 1:
                h = np.maximum(h, 0.0)
        return h

    def forward_backward(self, x: np.ndarray, grad_out_fn) -> tuple[np.ndarray, list[np.ndarray]]:
        """Forward pass, then backprop the gradient that grad_out_fn(outputs) gives. Returns the
        outputs and the gradient for each parameter."""
        activations = [x]
        h = x
        n_layers = len(self.params) // 2
        for i in range(n_layers):
            h = h @ self.params[2 * i] + self.params[2 * i + 1]
            if i < n_layers - 1:
                h = np.maximum(h, 0.0)
            activations.append(h)
        out = h
        g = grad_out_fn(out)
        grads: list[np.ndarray] = [np.empty(0)] * len(self.params)
        for i in reversed(range(n_layers)):
            a_in = activations[i]
            grads[2 * i] = a_in.T @ g
            grads[2 * i + 1] = g.sum(axis=0)
            if i > 0:
                g = (g @ self.params[2 * i].T) * (activations[i] > 0.0)
        return out, grads

    def copy_from(self, other: "Mlp") -> None:
        for mine, theirs in zip(self.params, other.params):
            mine[...] = theirs


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.params = params
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        correction1 = 1 - self.beta1 ** self.t
        correction2 = 1 - self.beta2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.beta1
            m += (1 - self.beta1) * g
            v *= self.beta2
            v += (1 - self.beta2) * g * g
            p -= self.lr * (m / correction1) / (np.sqrt(v / correction2) + self.eps)


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, N_FEATURES))
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity)
        self.next_states = np.zeros((capacity, N_FEATURES))
        self.dones = np.zeros(capacity)
        self.size = 0
        self.ptr = 0

    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray | None, done: bool) -> None:
        i = self.ptr
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        if next_state is None:
            self.next_states[i] = 0.0
        else:
            self.next_states[i] = next_state
        self.dones[i] = 1.0 if done else 0.0
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)


@dataclass(frozen=True)
class DqnSettings:
    hidden: int                     # units in each of the two hidden layers
    learning_rate: float            # Adam step size
    batch_size: int
    buffer_size: int                # steps kept in the replay buffer
    learn_start: int                # steps stored before the first update
    update_every: int               # one minibatch update every this many training steps
    target_sync_steps: int          # copy the online network to the target network this often
    epsilon_start: float
    epsilon_end: float
    decay_episodes: int             # ε falls linearly over this many training episodes
    reward_scale: float = 1000.0    # rewards are divided by this before learning
    huber_delta: float = 1.0
    gamma: float = 1.0              # discount on the next state's value


class DqnAgent:
    """Implements the project's Agent protocol. In a greedy episode it never learns and never
    draws from its random generator (spec R5)."""
    label = "DQN"

    def __init__(self, settings: DqnSettings, rng: np.random.Generator) -> None:
        self.settings = settings
        self.rng = rng
        sizes = [N_FEATURES, settings.hidden, settings.hidden, N_ACTIONS]
        self.online = Mlp(sizes, rng)
        self.target = Mlp(sizes, rng)
        self.target.copy_from(self.online)
        self.optimizer = Adam(self.online.params, settings.learning_rate)
        self.buffer = ReplayBuffer(settings.buffer_size)
        self.epsilon_schedule = LinearSchedule(start=settings.epsilon_start, end=settings.epsilon_end, steps=settings.decay_episodes)
        self.epsilon = settings.epsilon_start
        self.n_training_episodes_begun = 0
        self.n_training_steps = 0
        self.n_updates = 0
        self.features = FeatureBuilder()
        self.greedy = True
        self.state: np.ndarray | None = None
        self.action: Action | None = None
        self._batch_idx = np.arange(settings.batch_size)

    # Agent protocol

    def begin_episode(self, reading: Reading, *, greedy: bool) -> None:
        self.greedy = greedy
        if not greedy:
            self.epsilon = self.epsilon_schedule.value(self.n_training_episodes_begun)
            self.n_training_episodes_begun += 1
        self.state = self.features.reset(reading)
        self.action = self._choose_action(self.state)

    def act(self) -> Action:
        if self.action is None:
            raise RuntimeError("act called before begin_episode, or after the episode ended")
        return self.action

    def observe(self, reward: Reward, reading: Reading | None, is_terminal: IsTerminal) -> None:
        if self.state is None or self.action is None:
            raise RuntimeError("observe called before begin_episode, or after the episode ended")
        if is_terminal:
            next_state = None
        else:
            assert reading is not None
            next_state = self.features.update(self.action, reading)

        if not self.greedy:
            self.buffer.add(self.state, int(self.action), reward / self.settings.reward_scale, next_state, is_terminal)
            self.n_training_steps += 1
            s = self.settings
            if self.buffer.size >= s.learn_start and self.n_training_steps % s.update_every == 0:
                self._learn()
            if self.n_training_steps % s.target_sync_steps == 0:
                self.target.copy_from(self.online)

        self.state = next_state
        self.action = None if next_state is None else self._choose_action(next_state)

    # Learning

    def q_values(self, state: np.ndarray) -> np.ndarray:
        return self.online.forward(state[None, :])[0]

    def _choose_action(self, state: np.ndarray) -> Action:
        if not self.greedy and self.rng.random() < self.epsilon:
            return Action(int(self.rng.integers(N_ACTIONS)))
        return Action(int(np.argmax(self.q_values(state))))

    def _learn(self) -> float:
        s = self.settings
        idx = self.rng.integers(self.buffer.size, size=s.batch_size)
        states = self.buffer.states[idx]
        actions = self.buffer.actions[idx]
        rewards = self.buffer.rewards[idx]
        next_states = self.buffer.next_states[idx]
        dones = self.buffer.dones[idx]

        next_q = self.target.forward(next_states).max(axis=1)
        targets = rewards + s.gamma * (1.0 - dones) * next_q
        loss_holder = {}

        def grad_out(q: np.ndarray) -> np.ndarray:
            diff = q[self._batch_idx, actions] - targets
            loss_holder["loss"] = float(np.mean(np.where(np.abs(diff) <= s.huber_delta, 0.5 * diff ** 2, s.huber_delta * (np.abs(diff) - 0.5 * s.huber_delta))))
            g = np.zeros_like(q)
            g[self._batch_idx, actions] = np.clip(diff, -s.huber_delta, s.huber_delta) / s.batch_size
            return g

        _, grads = self.online.forward_backward(states, grad_out)
        self.optimizer.step(grads)
        self.n_updates += 1
        return loss_holder["loss"]


@dataclass(frozen=True)
class DqnSpec:
    """Implements AgentSpec, so the harness can build it like SarsaSpec."""
    settings: DqnSettings

    def build(self, *, seed: int) -> DqnAgent:
        return DqnAgent(self.settings, agent_rng(seed))
