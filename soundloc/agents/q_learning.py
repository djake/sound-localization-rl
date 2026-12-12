"""Q-learning (Sutton and Barto, 2nd ed., §6.5), the second algorithm (spec learning_agents.md §5,
D62)."""
from dataclasses import dataclass
from typing import override

from soundloc.agents.states import StateIdx
from soundloc.agents.tabular_agent import TabularAgent, TabularAgentSettings
from soundloc.environment import Action, Reward
from soundloc.seeding import agent_rng


class QLearningAgent(TabularAgent):
    label = "Q-learning"
    # As in the textbook's loop, the next action comes from the table after this step's update.
    chooses_next_action_before_update = False

    @override
    def _update(self, *, state: StateIdx, action: Action, reward: Reward, next_state: StateIdx | None, next_action: Action | None) -> None:
        """Q(s, a) ← Q(s, a) + α [r + max_a' Q(s', a') − Q(s, a)], with the max = 0 once the episode
        has ended.

        The target uses the best next action whatever the agent then does, exploration included:
        that is what makes Q-learning off-policy. There is no discount (γ = 1), as for SARSA.
        """
        if next_state is None:
            target = reward
        else:
            target = reward + float(self.q[next_state].max())
        self.q[state, action] += self.alpha * (target - self.q[state, action])


@dataclass(frozen=True)
class QLearningSpec:
    """A Q-learning agent's settings. Implements AgentSpec."""
    settings: TabularAgentSettings

    def build(self, *, seed: int) -> QLearningAgent:
        return QLearningAgent(settings=self.settings, rng=agent_rng(seed))

    def __str__(self) -> str:
        # Used in figure legends.
        return f"Q-learning (α₀ = {self.settings.alpha_start:g}, ε₀ = {self.settings.epsilon_start:g})"
