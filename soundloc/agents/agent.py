"""The interface every agent implements, and how agents are built.

The harness drives one episode like this:

    reading = sound_environment.reset(split, episode_idx)
    agent.begin_episode(reading, greedy=False)
    is_terminal = False
    while not is_terminal:
        action = agent.act()
        reading, reward, is_terminal = sound_environment.step(action)
        agent.observe(reward, reading, is_terminal)

The agent sees only readings and rewards, never the room, the heading, the source, or the step
count (spec learning_agents.md §2). Hand-written rules and learners implement the same interface,
so the harness trains and evaluates them the same way.
"""
from typing import Protocol

from soundloc.agents.bins import Bins
from soundloc.environment import Action, IsTerminal, Reading, Reward


class Agent(Protocol):

    def begin_episode(self, reading: Reading, *, greedy: bool) -> None:
        """Start an episode with its first reading.

        greedy=False is a training episode: explore and learn. greedy=True is an evaluation
        episode: no exploring, no learning, and no draws from the agent's random generator, so
        how often the harness evaluates can never change what is learned (spec R5).
        """
        ...

    def act(self) -> Action:
        """The action for the current step. Called exactly once per step, after begin_episode
        or after an observe that did not end the episode."""
        ...

    def observe(self, reward: Reward, reading: Reading | None, is_terminal: IsTerminal) -> None:
        """The result of the action just returned by act.

        If the episode is over, reading is None. It ended either because the agent declared or
        because it used its last allowed action; the agent can tell which from its own last
        action. Either way there is nothing after it to learn from (spec §4.6).
        """
        ...


class AgentSpec(Protocol):
    """Everything that defines an agent except its seed and the bins, which build() takes.

    Each kind of agent has its own spec: a frozen dataclass of its settings. The bins come from
    the experiment, so every agent in an experiment reads the readings the same way.
    """

    def build(self, *, seed: int, bins: Bins) -> Agent: ...
