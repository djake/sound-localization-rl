"""Deep Sarsa: episodic semi-gradient Sarsa (Sutton and Barto, 2nd ed., §10.1) with a neural network
(spec learning_agents.md §8).

It is the DQN agent with Sarsa's target: the value of the action the agent actually took next, not
of the best-looking one. Like DQN it learns from a replay buffer, whose older steps were chosen by
earlier versions of the agent, so it is only approximately on-policy.
"""
from dataclasses import dataclass
from typing import override

import numpy as np

from soundloc.agents.network_agent import NetworkAgent, NetworkAgentSettings
from soundloc.seeding import agent_rng


class DeepSarsaAgent(NetworkAgent):
    label = "Deep Sarsa"
    chooses_next_action_before_learning = True

    @override
    def _next_values(self, *, next_features: np.ndarray, next_actions: np.ndarray) -> np.ndarray:
        """Q(s', a'), scored by the target network, where a' is the action taken next, exploration
        included."""
        return self.target_network.q_values(next_features)[np.arange(len(next_actions)), next_actions]


@dataclass(frozen=True)
class DeepSarsaSpec:
    """A deep Sarsa agent's settings. Implements AgentSpec."""
    settings: NetworkAgentSettings

    def build(self, *, seed: int) -> DeepSarsaAgent:
        return DeepSarsaAgent(settings=self.settings, rng=agent_rng(seed))

    def __str__(self) -> str:
        # Used in figure legends.
        return "Deep Sarsa"
