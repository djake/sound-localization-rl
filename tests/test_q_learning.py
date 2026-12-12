"""Q-learning's update (D62). AT24 and AT25 run for Q-learning too, in test_sarsa.py."""
from dataclasses import replace

import numpy as np
import pytest

from soundloc.agents.q_learning import QLearningAgent, QLearningSpec
from soundloc.agents.sarsa import SarsaSpec
from soundloc.environment import Action
from soundloc.experiments.e1 import E1

CENTERED = (0.0, 0.0)
SPEC_AGENT_SETTINGS = E1[0].agent.settings
SPEC_Q_LEARNING = QLearningSpec(SPEC_AGENT_SETTINGS)


def no_exploration(alpha):
    """Settings with no exploration and a fixed learning rate, so every number can be worked out."""
    return replace(SPEC_AGENT_SETTINGS, alpha_start=alpha, alpha_end_factor=1.0, epsilon_start=0.0, epsilon_end=0.0)


def test_q_learning_update_by_hand():
    agent = QLearningSpec(no_exploration(0.5)).build(seed=0)
    agent.begin_episode(CENTERED, greedy=False)
    assert agent.act() == Action.TURN_LEFT                   # all Q equal: lowest code

    agent.observe(-1.0, CENTERED, False)
    # Q(362, left) ← 1000 + 0.5 · (−1 + max Q(s', ·) − 1000) = 999.5
    assert agent.q[362, Action.TURN_LEFT] == 999.5
    next_state = agent.state
    assert agent.act() == Action.TURN_LEFT

    agent.observe(900.0, None, True)
    # The episode is over, so the target is the reward alone: 1000 + 0.5 · (900 − 1000) = 950
    assert agent.q[next_state, Action.TURN_LEFT] == 950.0


def test_q_learning_updates_toward_the_best_next_value_whatever_it_does_next():
    # Always explore, so the next action is random and usually not the best one.
    settings = replace(SPEC_AGENT_SETTINGS, alpha_start=1.0, alpha_end_factor=1.0, epsilon_start=1.0, epsilon_end=1.0)
    agent = QLearningSpec(settings).build(seed=3)
    n_checked = 0
    for _ in range(20):
        agent.q[:] = np.arange(4.0)                          # Q(s, a) = a in every state
        agent.begin_episode(CENTERED, greedy=False)
        state, action = agent.state, agent.act()
        if action == Action.DECLARE:
            continue
        agent.observe(0.0, CENTERED, False)
        # With α = 1, Q(s, a) becomes r + max Q(s', ·) = 3, whatever the agent does next.
        assert agent.q[state, action] == 3.0
        n_checked += 1
    assert n_checked > 0


def test_q_learning_chooses_its_next_action_after_the_update():
    """When a step leads back to the same state, the next action comes from the updated table
    (Sutton & Barto §6.5). SARSA chooses before its update (§6.4), so it differs here."""
    def last_listen(spec_kind):
        agent = spec_kind(no_exploration(1.0)).build(seed=0)
        agent.q[:] = [0.0, 0.0, 1.0, 0.0]                    # listening looks best everywhere
        agent.begin_episode(CENTERED, greedy=False)
        for _ in range(3):                                  # the listen count reaches its cap of 3
            assert agent.act() == Action.LISTEN
            agent.observe(0.0, CENTERED, False)
        state = agent.state
        agent.q[state] = [0.0, 0.0, 5.0, 0.0]
        assert agent.act() == Action.LISTEN
        agent.observe(-10.0, CENTERED, False)
        assert agent.state == state                         # a capped listen leaves the state as it was
        return agent, state

    agent, state = last_listen(QLearningSpec)
    # Q(s, listen) ← −10 + max Q(s, ·) = −10 + 5 = −5, so turning left (0) is now best.
    assert agent.q[state, Action.LISTEN] == -5.0
    assert agent.act() == Action.TURN_LEFT

    sarsa, state = last_listen(SarsaSpec)
    # SARSA chose listen before updating, and updated toward it: −10 + Q(s, listen) = −5.
    assert sarsa.q[state, Action.LISTEN] == -5.0
    assert sarsa.act() == Action.LISTEN


def test_a_sarsa_policy_is_refused(tmp_path):
    SarsaSpec(SPEC_AGENT_SETTINGS).build(seed=0).save_policy(tmp_path / "policy.npz")
    with pytest.raises(ValueError, match="SARSA"):
        SPEC_Q_LEARNING.build(seed=0).load_policy(tmp_path / "policy.npz")


def test_q_learning_spec_name():
    assert str(SPEC_Q_LEARNING) == "Q-learning (α₀ = 0.01, ε₀ = 0.1)"
    assert isinstance(SPEC_Q_LEARNING.build(seed=0), QLearningAgent)
