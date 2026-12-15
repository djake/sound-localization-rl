"""What every tabular agent shares: the Q table, the state builder, the schedules, and
ε-greedy action choice. An agent such as SARSA subclasses TabularAgent and writes only its update.

This follows TabularEpsilonGreedyAgent from Jake's assignment 3, adapted to this project's agent
interface (soundloc/agents/agent.py): the agent builds its own state from the readings, and a
greedy flag per episode replaces a separate predict method (spec learning_agents.md §2, §5).
"""
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from soundloc.agents import policy_io
from soundloc.agents.even_bins_state import EvenBinsState, EvenBinsStateBuilder
from soundloc.agents.schedules import LinearSchedule
from soundloc.agents.states import StateBuilder, StateIdx
from soundloc.environment import Action, IsTerminal, Reading, Reward

N_ACTIONS = len(Action)


@dataclass(frozen=True)
class LearningSettings(ABC):
    """The hyperparameters of every tabular agent, whatever its state. The spec's values are in
    §4.10; experiments write them out in full (e.g. soundloc/experiments/e1.py). Each subclass
    adds the settings of one kind of state."""
    # Names the kind of state in saved policies. Every subclass sets it.
    state_name: ClassVar[str]

    alpha_start: float
    epsilon_start: float
    # The learning rate and ε both fall linearly over this many training episodes, then stay put.
    decay_episodes: int
    # The learning rate ends at alpha_start × alpha_end_factor.
    alpha_end_factor: float
    epsilon_end: float
    # Every Q value starts here. 1000 is the most an episode can return, so every action looks
    # promising until it has been tried: optimistic, so the agent explores early on.
    q_init: float

    def __post_init__(self) -> None:
        if not 0 < self.alpha_start <= 1:
            raise ValueError(f"alpha_start must be in (0, 1], got {self.alpha_start}")
        if not 0 < self.alpha_end_factor <= 1:
            raise ValueError(f"alpha_end_factor must be in (0, 1], got {self.alpha_end_factor}")
        for name in ("epsilon_start", "epsilon_end"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {getattr(self, name)}")
        if self.decay_episodes < 1:
            raise ValueError(f"decay_episodes must be at least 1, got {self.decay_episodes}")

    @abstractmethod
    def build_state_builder(self) -> StateBuilder | EvenBinsStateBuilder: ...

    @abstractmethod
    def state_settings(self) -> dict[str, Any]:
        """The settings that give states their meaning, as they appear in asdict(self). A saved
        policy can only be used by an agent with the same ones."""
        ...


@dataclass(frozen=True)
class TabularAgentSettings(LearningSettings):
    """A tabular agent with E1's state (states.py)."""
    state_name: ClassVar[str] = "option_b_ild"

    # Where the state builder splits readings into left, center, and right (spec §4.4). ITD's
    # center edge is about half the ITD change from one turn (86 µs); its far edge separates
    # sources off to the side from those nearly ahead or behind. The ILD edge is half of ILD's
    # one-turn change (2.08 dB), rounded.
    itd_center_edge_us: float
    itd_far_edge_us: float
    ild_edge_db: float

    def build_state_builder(self) -> StateBuilder:
        return StateBuilder(**self.state_settings())

    def state_settings(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in ("itd_center_edge_us", "itd_far_edge_us", "ild_edge_db")}


@dataclass(frozen=True)
class EvenBinsAgentSettings(LearningSettings):
    """A tabular agent with evenly spaced bins (even_bins_state.py)."""
    state_name: ClassVar[str] = "even_bins"

    state: EvenBinsState

    def build_state_builder(self) -> EvenBinsStateBuilder:
        return EvenBinsStateBuilder(self.state)

    def state_settings(self) -> dict[str, Any]:
        return {"state": asdict(self.state)}


class TabularAgent(ABC):
    """An agent with a table of action values, Q[state][action].

    In a training episode it chooses ε-greedily and updates Q after every action. In a greedy
    episode it always takes the best action, ties going to the lowest action code, and changes
    nothing: not Q, not the schedules, and not its random generator (spec R5).
    """
    # Name of the method in figure legends and policy files, e.g. "SARSA". Every subclass sets it.
    label: ClassVar[str]

    def __init__(self, settings: LearningSettings, rng: np.random.Generator) -> None:
        self.settings = settings
        self.rng = rng
        self.state_builder = settings.build_state_builder()
        self.q = np.full((self.state_builder.n_states, N_ACTIONS), settings.q_init, dtype=np.float64)

        self.alpha_schedule = LinearSchedule(
            start=settings.alpha_start, end=settings.alpha_start * settings.alpha_end_factor, steps=settings.decay_episodes,
        )
        self.epsilon_schedule = LinearSchedule(
            start=settings.epsilon_start, end=settings.epsilon_end, steps=settings.decay_episodes,
        )
        # Counts training episodes only, so evaluation can't move the schedules.
        self.n_training_episodes_begun = 0
        self.alpha = settings.alpha_start
        self.epsilon = settings.epsilon_start

        # The current episode, set by begin_episode.
        self.greedy = True
        self.state: StateIdx | None = None
        self.action: Action | None = None

    def begin_episode(self, reading: Reading, *, greedy: bool) -> None:
        self.greedy = greedy
        if not greedy:
            self.alpha = self.alpha_schedule.value(self.n_training_episodes_begun)
            self.epsilon = self.epsilon_schedule.value(self.n_training_episodes_begun)
            self.n_training_episodes_begun += 1
        self.state = self.state_builder.reset(reading)
        self.action = self._choose_action(self.state)

    def act(self) -> Action:
        if self.action is None:
            raise RuntimeError("act called before begin_episode, or after the episode ended")
        return self.action

    def observe(self, reward: Reward, reading: Reading | None, is_terminal: IsTerminal) -> None:
        if self.state is None or self.action is None:
            raise RuntimeError("observe called before begin_episode, or after the episode ended")

        if is_terminal:
            # Declared, or out of actions. Either way nothing follows to learn from (§4.6).
            next_state, next_action = None, None
        else:
            assert reading is not None
            next_state = self.state_builder.update(self.action, reading)
            # Chosen now, so that SARSA can update toward the action it will actually take.
            next_action = self._choose_action(next_state)

        if not self.greedy:
            self._update(
                state=self.state, action=self.action, reward=reward, next_state=next_state, next_action=next_action,
            )

        self.state, self.action = next_state, next_action

    @abstractmethod
    def _update(self, *, state: StateIdx, action: Action, reward: Reward, next_state: StateIdx | None, next_action: Action | None) -> None:
        """Update Q after one action. next_state and next_action are None when the episode has
        just ended."""
        ...

    def greedy_action(self, state: StateIdx) -> Action:
        # np.argmax returns the first of equal values, so ties go to the lowest action code.
        return Action(int(np.argmax(self.q[state])))

    def _choose_action(self, state: StateIdx) -> Action:
        if not self.greedy and self.rng.random() < self.epsilon:
            return Action(int(self.rng.integers(N_ACTIONS)))
        return self.greedy_action(state)

    # Saved policies (spec learning_agents.md §6)

    def save_policy(self, path: Path) -> None:
        meta = {
            "agent": self.label,
            "settings": asdict(self.settings),
            "state": self.settings.state_name,
            "n_training_episodes_begun": self.n_training_episodes_begun,
            "alpha": self.alpha,
            "epsilon": self.epsilon,
        }
        policy_io.save_policy(path, q=self.q, meta=meta)

    def load_policy(self, path: Path) -> None:
        """Replace this agent's Q table with a saved one. The saved policy must have been learned
        by the same kind of agent with the same state settings, or its states would mean
        something else."""
        q, meta = policy_io.load_policy(path)
        if meta["agent"] != self.label:
            raise ValueError(f"{path} holds a {meta['agent']} policy, not {self.label}")
        if meta["state"] != self.settings.state_name:
            raise ValueError(f"{path} was learned with the state {meta['state']}, not {self.settings.state_name}")
        for name, value in self.settings.state_settings().items():
            if meta["settings"][name] != value:
                raise ValueError(f"{path} was learned with {name} = {meta['settings'][name]}, not {value}")
        if q.shape != self.q.shape:
            raise ValueError(f"{path} has a Q table of shape {q.shape}, expected {self.q.shape}")
        self.q = q
        self.n_training_episodes_begun = meta["n_training_episodes_begun"]
        self.alpha = meta["alpha"]
        self.epsilon = meta["epsilon"]
