"""What every network agent shares: the inputs, the network and its optimizer, the replay buffer, and
ε-greedy action choice. An agent such as DQN subclasses NetworkAgent and writes only its learning
target (spec learning_agents.md §8).

Where the tabular agents sort each cue into bins and look the state up in a table, these give the
same five parts of the state to a small neural network as numbers. Adapted from Harris's spike
(branch spike-dqn-compute).

With sees_action_count, the network also sees how many actions the agent has taken. The episode ends
after a fixed number, so without the count "listen again" leads to a state that looks the same as
this one, and an overestimate can feed itself.

The network, its gradients and the optimizer are written in numpy.
"""
import json
import platform
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from soundloc.agents.schedules import LinearSchedule
from soundloc.environment import Action, IsTerminal, Reading, Reward

N_ACTIONS = len(Action)
# Each input is divided by a rough size of its own, so that all of them are around −1 to 1.
ITD_SCALE_US = 300.0
ILD_SCALE_DB = 10.0
LISTENS_SCALE = 5.0
ACTIONS_SCALE = 50.0

# Stands for "no next action" in the replay buffer.
NO_ACTION = -1

# What the network sees: one number for each part of the state.
type Features = np.ndarray


@dataclass(frozen=True)
class NetworkAgentSettings:
    """The hyperparameters of every network agent. Experiments write them out in full."""
    # Units in each of the two hidden layers.
    hidden_units: int
    # The step size of the Adam optimizer.
    learning_rate: float
    # Steps per update, drawn at random from the replay buffer.
    batch_size: int
    # The most recent training steps the replay buffer keeps.
    buffer_size: int
    # Training steps taken before the first update.
    learn_start: int
    # One update every this many training steps.
    update_every: int
    # Copy the network being trained to the target network every this many training steps.
    target_copy_every: int
    epsilon_start: float
    epsilon_end: float
    # ε falls linearly over this many training episodes, then stays put.
    decay_episodes: int
    # The discount on the next state's value.
    gamma: float
    # Rewards are divided by this before learning, so the network's outputs are around 1.
    reward_scale: float
    # Whether the network also sees how many actions the agent has taken this episode.
    sees_action_count: bool

    def __post_init__(self) -> None:
        for name in ("hidden_units", "batch_size", "buffer_size", "update_every", "target_copy_every", "decay_episodes"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        if not self.batch_size <= self.learn_start <= self.buffer_size:
            raise ValueError(f"learn_start must be between batch_size and buffer_size, got {self.learn_start}")
        for name in ("learning_rate", "reward_scale"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        for name in ("epsilon_start", "epsilon_end", "gamma"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {getattr(self, name)}")


class FeatureBuilder:
    """Turns an episode's readings and actions into the network's inputs. The same five parts as the
    tabular state (states.py), but as numbers rather than bins, and with no cap on the listens:

    0  mean ITD at the current heading
    1  mean ILD at the current heading
    2  listens at the current heading
    3  final mean ITD at the previous heading (0 before the first turn)
    4  1 if the last turn was left, otherwise 0
    5  1 if the last turn was right, otherwise 0
    6  actions taken this episode (only if sees_action_count)
    """

    def __init__(self, *, sees_action_count: bool) -> None:
        self.sees_action_count = sees_action_count
        self.n_features = 7 if sees_action_count else 6
        # What has been heard at the current heading.
        self.itd_sum = 0.0
        self.ild_sum = 0.0
        self.n_readings = 0
        # What happened at the previous heading.
        self.previous_itd = 0.0
        self.last_turn: Action | None = None
        self.actions_taken = 0

    def reset(self, reading: Reading) -> Features:
        self.previous_itd = 0.0
        self.last_turn = None
        self.actions_taken = 0
        self._start_heading(reading)
        return self._features()

    def update(self, action: Action, reading: Reading) -> Features:
        match action:
            case Action.LISTEN:
                self._add(reading)
            case Action.TURN_LEFT | Action.TURN_RIGHT:
                self.previous_itd = self.itd_sum / self.n_readings
                self.last_turn = action
                self._start_heading(reading)
            case _:
                raise ValueError(f"update takes a turn or a listen, got {action!r}")
        self.actions_taken += 1
        return self._features()

    def _features(self) -> Features:
        features = [
            self.itd_sum / self.n_readings / ITD_SCALE_US,
            self.ild_sum / self.n_readings / ILD_SCALE_DB,
            # The reading heard on arriving at a heading isn't a listen.
            (self.n_readings - 1) / LISTENS_SCALE,
            self.previous_itd / ITD_SCALE_US,
            float(self.last_turn == Action.TURN_LEFT),
            float(self.last_turn == Action.TURN_RIGHT),
        ]
        if self.sees_action_count:
            features.append(self.actions_taken / ACTIONS_SCALE)
        return np.array(features)

    def _start_heading(self, reading: Reading) -> None:
        self.itd_sum = 0.0
        self.ild_sum = 0.0
        self.n_readings = 0
        self._add(reading)

    def _add(self, reading: Reading) -> None:
        itd_us, ild_db = reading
        self.itd_sum += itd_us
        self.ild_sum += ild_db
        self.n_readings += 1


class Network:
    """Two hidden layers of ReLU units, then one output for each action: its Q value."""

    def __init__(self, *, n_inputs: int, hidden_units: int, rng: np.random.Generator) -> None:
        sizes = (n_inputs, hidden_units, hidden_units, N_ACTIONS)
        # Weights and biases, layer by layer. He initialization, as is usual for ReLU.
        self.parameters: list[np.ndarray] = []
        for n_in, n_out in zip(sizes, sizes[1:]):
            self.parameters.append(rng.normal(0.0, np.sqrt(2 / n_in), (n_in, n_out)))
            self.parameters.append(np.zeros(n_out))

    def q_values(self, features: np.ndarray) -> np.ndarray:
        """One row of Q values for each row of features."""
        w1, b1, w2, b2, w3, b3 = self.parameters
        hidden1 = np.maximum(features @ w1 + b1, 0.0)
        hidden2 = np.maximum(hidden1 @ w2 + b2, 0.0)
        return hidden2 @ w3 + b3

    def gradients(self, features: np.ndarray, actions: np.ndarray, targets: np.ndarray) -> list[np.ndarray]:
        """The gradient of the mean Huber loss between Q(s, a) and its target, for each parameter."""
        w1, b1, w2, b2, w3, b3 = self.parameters
        hidden1 = np.maximum(features @ w1 + b1, 0.0)
        hidden2 = np.maximum(hidden1 @ w2 + b2, 0.0)
        q = hidden2 @ w3 + b3

        rows = np.arange(len(actions))
        at_output = np.zeros_like(q)
        # The Huber loss is squared error up to 1 and linear beyond, so its slope is clipped.
        at_output[rows, actions] = np.clip(q[rows, actions] - targets, -1.0, 1.0) / len(actions)
        at_hidden2 = (at_output @ w3.T) * (hidden2 > 0)
        at_hidden1 = (at_hidden2 @ w2.T) * (hidden1 > 0)
        return [
            features.T @ at_hidden1, at_hidden1.sum(axis=0),
            hidden1.T @ at_hidden2, at_hidden2.sum(axis=0),
            hidden2.T @ at_output, at_output.sum(axis=0),
        ]

    def copy_from(self, parameters: list[np.ndarray]) -> None:
        for mine, theirs in zip(self.parameters, parameters, strict=True):
            mine[...] = theirs


class Adam:
    """The Adam optimizer (Kingma and Ba, 2015), with its usual constants."""
    BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

    def __init__(self, parameters: list[np.ndarray], learning_rate: float) -> None:
        self.parameters = parameters
        self.learning_rate = learning_rate
        self.means = [np.zeros_like(parameter) for parameter in parameters]
        self.squares = [np.zeros_like(parameter) for parameter in parameters]
        self.n_updates = 0

    def update(self, gradients: list[np.ndarray]) -> None:
        self.n_updates += 1
        mean_correction = 1 - self.BETA1 ** self.n_updates
        square_correction = 1 - self.BETA2 ** self.n_updates
        for parameter, gradient, mean, square in zip(self.parameters, gradients, self.means, self.squares, strict=True):
            mean += (1 - self.BETA1) * (gradient - mean)
            square += (1 - self.BETA2) * (gradient ** 2 - square)
            parameter -= self.learning_rate * (mean / mean_correction) / (np.sqrt(square / square_correction) + self.EPS)


class ReplayBuffer:
    """The most recent training steps. Once full, each new step replaces the oldest."""

    def __init__(self, *, size: int, n_features: int) -> None:
        self.features = np.zeros((size, n_features))
        self.actions = np.zeros(size, np.int64)
        self.rewards = np.zeros(size)
        # All zeros where the episode ended, and never used there.
        self.next_features = np.zeros((size, n_features))
        self.is_terminal = np.zeros(size, bool)
        # NO_ACTION where the episode ended, or where the agent doesn't choose ahead.
        self.next_actions = np.full(size, NO_ACTION, np.int64)
        self.n_added = 0

    def __len__(self) -> int:
        return min(self.n_added, len(self.actions))

    def add(self, *, features: Features, action: Action, reward: float, next_features: Features | None, next_action: Action | None) -> None:
        i = self.n_added % len(self.actions)
        self.features[i] = features
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_features[i] = 0.0 if next_features is None else next_features
        self.is_terminal[i] = next_features is None
        self.next_actions[i] = NO_ACTION if next_action is None else next_action
        self.n_added += 1


class NetworkAgent(ABC):
    """An agent whose Q values come from a network. A subclass such as DqnAgent writes only its
    learning target.

    In a training episode it chooses ε-greedily, stores every step, and learns from random past
    steps. In a greedy episode it always takes the best action, ties going to the lowest action
    code, and changes nothing (spec R5)."""
    # Name of the method in figure legends and policy files, e.g. "DQN". Every subclass sets it.
    label: ClassVar[str]
    # Whether the next action is chosen before learning, so the target can use it (Sarsa), or after,
    # so it uses what was just learned (Q-learning).
    chooses_next_action_before_learning: ClassVar[bool]

    def __init__(self, settings: NetworkAgentSettings, rng: np.random.Generator) -> None:
        self.settings = settings
        self.rng = rng
        self.feature_builder = FeatureBuilder(sees_action_count=settings.sees_action_count)
        n_features = self.feature_builder.n_features
        self.network = Network(n_inputs=n_features, hidden_units=settings.hidden_units, rng=rng)
        self.target_network = Network(n_inputs=n_features, hidden_units=settings.hidden_units, rng=rng)
        self.target_network.copy_from(self.network.parameters)
        self.optimizer = Adam(self.network.parameters, settings.learning_rate)
        self.buffer = ReplayBuffer(size=settings.buffer_size, n_features=n_features)

        self.epsilon_schedule = LinearSchedule(start=settings.epsilon_start, end=settings.epsilon_end, steps=settings.decay_episodes)
        self.epsilon = settings.epsilon_start
        # Both count training only, so evaluation can't change what is learned.
        self.n_training_episodes_begun = 0
        self.n_training_steps = 0

        # The current episode, set by begin_episode.
        self.greedy = True
        self.features: Features | None = None
        self.action: Action | None = None

    def begin_episode(self, reading: Reading, *, greedy: bool) -> None:
        self.greedy = greedy
        if not greedy:
            self.epsilon = self.epsilon_schedule.value(self.n_training_episodes_begun)
            self.n_training_episodes_begun += 1
        self.features = self.feature_builder.reset(reading)
        self.action = self._choose_action(self.features)

    def act(self) -> Action:
        if self.action is None:
            raise RuntimeError("act called before begin_episode, or after the episode ended")
        return self.action

    def observe(self, reward: Reward, reading: Reading | None, is_terminal: IsTerminal) -> None:
        if self.features is None or self.action is None:
            raise RuntimeError("observe called before begin_episode, or after the episode ended")

        if is_terminal:
            # Declared, or out of actions. Either way nothing follows to learn from (§4.6).
            next_features = None
        else:
            assert reading is not None
            next_features = self.feature_builder.update(self.action, reading)

        next_action = None
        if next_features is not None and self.chooses_next_action_before_learning:
            next_action = self._choose_action(next_features)

        if not self.greedy:
            self.buffer.add(
                features=self.features, action=self.action, reward=reward / self.settings.reward_scale,
                next_features=next_features, next_action=next_action,
            )
            self.n_training_steps += 1
            if self.n_training_steps >= self.settings.learn_start and self.n_training_steps % self.settings.update_every == 0:
                self._learn()
            if self.n_training_steps % self.settings.target_copy_every == 0:
                self.target_network.copy_from(self.network.parameters)

        if next_features is not None and not self.chooses_next_action_before_learning:
            next_action = self._choose_action(next_features)
        self.features, self.action = next_features, next_action

    def greedy_action(self, features: Features) -> Action:
        # np.argmax returns the first of equal values, so ties go to the lowest action code.
        return Action(int(np.argmax(self.network.q_values(features))))

    def _choose_action(self, features: Features) -> Action:
        if not self.greedy and self.rng.random() < self.epsilon:
            return Action(int(self.rng.integers(N_ACTIONS)))
        return self.greedy_action(features)

    def _learn(self) -> None:
        """One update toward r + γ · (the next state's value), on steps drawn at random from the
        buffer. Nothing follows a step that ended its episode."""
        batch = self.rng.integers(len(self.buffer), size=self.settings.batch_size)
        next_values = self._next_values(next_features=self.buffer.next_features[batch], next_actions=self.buffer.next_actions[batch])
        targets = self.buffer.rewards[batch] + self.settings.gamma * np.where(self.buffer.is_terminal[batch], 0.0, next_values)
        self.optimizer.update(self.network.gradients(self.buffer.features[batch], self.buffer.actions[batch], targets))

    @abstractmethod
    def _next_values(self, *, next_features: np.ndarray, next_actions: np.ndarray) -> np.ndarray:
        """The value of each next state, one per row of next_features. This is the learning rule.
        Rows where the episode ended hold zeros and NO_ACTION, and their result is ignored."""
        ...

    # Saved policies (spec learning_agents.md §8)

    def save_policy(self, path: Path) -> None:
        """The network, enough to act greedily. Training can't be resumed from it: the replay buffer
        and the optimizer aren't saved."""
        meta = {
            "agent": self.label,
            "settings": asdict(self.settings),
            "n_training_episodes_begun": self.n_training_episodes_begun,
            "epsilon": self.epsilon,
            "versions": {"python": platform.python_version(), "numpy": np.__version__},
        }
        np.savez(
            path, meta_json=json.dumps(meta),
            **{f"parameter_{i}": parameter for i, parameter in enumerate(self.network.parameters)},
        )

    def load_policy(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as contents:
            meta = json.loads(str(contents["meta_json"]))
            if meta["agent"] != self.label:
                raise ValueError(f"{path} holds a {meta['agent']} policy, not {self.label}")
            for name in ("hidden_units", "sees_action_count"):
                saved, ours = meta["settings"][name], getattr(self.settings, name)
                if saved != ours:
                    raise ValueError(f"{path} was learned with {name} = {saved}, not {ours}")
            parameters = [contents[f"parameter_{i}"] for i in range(len(self.network.parameters))]
        self.network.copy_from(parameters)
        self.target_network.copy_from(parameters)
        self.n_training_episodes_begun = meta["n_training_episodes_begun"]
        self.epsilon = meta["epsilon"]
