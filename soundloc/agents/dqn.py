"""Deep Q-learning (DQN; Mnih et al., 2015): Q-learning with a network (spec learning_agents.md §8).

double_q turns on Double DQN (van Hasselt et al., 2016). The network being trained picks the next
action and the target network scores it, so one network's lucky overestimate isn't taken at face
value.
"""
from dataclasses import dataclass
from typing import override

import numpy as np

from soundloc.agents.network_agent import NetworkAgent, NetworkAgentSettings
from soundloc.seeding import agent_rng


@dataclass(frozen=True)
class DqnSettings(NetworkAgentSettings):
    double_q: bool


class DqnAgent(NetworkAgent):
    label = "DQN"
    chooses_next_action_before_learning = False
    settings: DqnSettings

    @override
    def _next_values(self, *, next_features: np.ndarray, next_actions: np.ndarray) -> np.ndarray:
        """Q(s', a') for the best-looking a', whatever the agent does next: that is what makes
        Q-learning off-policy. The target network always scores a'. With double_q the network being
        trained picks it; otherwise the target network does that too."""
        target_q = self.target_network.q_values(next_features)
        picking_q = self.network.q_values(next_features) if self.settings.double_q else target_q
        return target_q[np.arange(len(target_q)), np.argmax(picking_q, axis=1)]


@dataclass(frozen=True)
class DqnSpec:
    """A DQN agent's settings. Implements AgentSpec."""
    settings: DqnSettings

    def build(self, *, seed: int) -> DqnAgent:
        return DqnAgent(settings=self.settings, rng=agent_rng(seed))

    def __str__(self) -> str:
        # Used in figure legends.
        return "DQN"
