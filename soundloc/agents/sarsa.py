"""SARSA (Sutton and Barto, 2nd ed., §6.4), the project's agent (spec learning_agents.md §5)."""
from dataclasses import dataclass
from typing import override

from soundloc.agents.states import StateIdx
from soundloc.agents.tabular_agent import TabularAgent, TabularAgentSettings
from soundloc.environment import Action, Reward
from soundloc.seeding import agent_rng


class SarsaAgent(TabularAgent):
    label = "SARSA"
    chooses_next_action_before_update = True

    @override
    def _update(self, *, state: StateIdx, action: Action, reward: Reward, next_state: StateIdx | None, next_action: Action | None) -> None:
        """Q(s, a) ← Q(s, a) + α [r + Q(s', a') − Q(s, a)], with Q(s', a') = 0 once the episode
        has ended.

        a' is the action the agent will actually take next, exploration included: that is what
        makes SARSA on-policy. There is no discount (γ = 1), since every episode ends within 50
        actions.
        """
        if next_state is None or next_action is None:
            target = reward
        else:
            target = reward + self.q[next_state, next_action]
        self.q[state, action] += self.alpha * (target - self.q[state, action])


@dataclass(frozen=True)
class SarsaSpec:
    """A SARSA agent's settings. Implements AgentSpec."""
    settings: TabularAgentSettings

    def build(self, *, seed: int) -> SarsaAgent:
        return SarsaAgent(settings=self.settings, rng=agent_rng(seed))

    def __str__(self) -> str:
        # Used in figure legends.
        return f"SARSA (α₀ = {self.settings.alpha_start:g}, ε₀ = {self.settings.epsilon_start:g})"
