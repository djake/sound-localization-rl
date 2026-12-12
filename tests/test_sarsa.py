"""SARSA: its update, AT24 (agents keep the contract), AT25 (saved policies round-trip), and
AT3 items 1 and 3 (agents on the same seed face the same episodes).

AT24 and AT25 run for every tabular agent kind, SARSA and Q-learning (D62); Q-learning's own
update is tested in test_q_learning.py.

Everything runs on the formula front end, so it is fast. AT26, which checks that SARSA actually
learns, is a slow test still to come.
"""
from dataclasses import replace

import numpy as np
import pytest

from soundloc.agents.q_learning import QLearningSpec
from soundloc.agents.sarsa import SarsaAgent, SarsaSpec
from soundloc.environment import Action, Split
from soundloc.experiments.e1 import E1, SOUND_ENVIRONMENT
from soundloc.sound_environment import FormulaFrontEnd, SoundEnvironment

CENTERED = (0.0, 0.0)


# The spec's settings, as written out in E1 (E1's first setting has the spec's α and ε).
SPEC_AGENT_SETTINGS = E1[0].agent.settings
SPEC_SARSA = SarsaSpec(SPEC_AGENT_SETTINGS)
# Every tabular agent kind, for the tests every agent must pass.
AGENT_KINDS = [SarsaSpec, QLearningSpec]


def make_sound_environment(seed=7):
    rooms = {"room": FormulaFrontEnd()}
    return SoundEnvironment(
        training_rooms=rooms, test_rooms=rooms, settings=replace(SOUND_ENVIRONMENT.settings, sigma_us=20),
        seed=seed, eval_seed=11,
    )


def run_episode(agent, sound_environment, split, episode_idx, *, greedy):
    """One episode, driven as the harness will drive it. Returns the total reward."""
    room = "room" if split == Split.TEST else None
    reading = sound_environment.reset(split, episode_idx, room=room)
    agent.begin_episode(reading, greedy=greedy)
    total, is_terminal = 0.0, False
    while not is_terminal:
        reading, reward, is_terminal = sound_environment.step(agent.act())
        agent.observe(reward, reading, is_terminal)
        total += reward
    return total


def train(agent, sound_environment, n_episodes, *, evaluate_every=None):
    for episode_idx in range(n_episodes):
        run_episode(agent, sound_environment, Split.TRAIN, episode_idx, greedy=False)
        if evaluate_every and (episode_idx + 1) % evaluate_every == 0:
            for validation_idx in range(40):
                run_episode(agent, sound_environment, Split.VALIDATION, validation_idx, greedy=True)


# The SARSA update, worked by hand

def no_exploration(alpha):
    """Settings with no exploration and a fixed learning rate, so every number can be worked out."""
    return replace(SPEC_AGENT_SETTINGS, alpha_start=alpha, alpha_end_factor=1.0, epsilon_start=0.0, epsilon_end=0.0)


def test_sarsa_update_by_hand():
    agent = SarsaSpec(no_exploration(0.5)).build(seed=0)
    agent.begin_episode(CENTERED, greedy=False)
    assert agent.act() == Action.TURN_LEFT                   # all Q equal: lowest code

    agent.observe(-1.0, CENTERED, False)
    # Q(362, left) ← 1000 + 0.5 · (−1 + Q(s', left) − 1000) = 999.5
    assert agent.q[362, Action.TURN_LEFT] == 999.5
    next_state = agent.state
    assert agent.act() == Action.TURN_LEFT

    agent.observe(900.0, None, True)
    # The episode is over, so the target is the reward alone: 1000 + 0.5 · (900 − 1000) = 950
    assert agent.q[next_state, Action.TURN_LEFT] == 950.0


def test_sarsa_updates_toward_the_action_it_actually_takes_next():
    # Always explore, so the next action is random and usually not the best one.
    settings = replace(SPEC_AGENT_SETTINGS, alpha_start=1.0, alpha_end_factor=1.0, epsilon_start=1.0, epsilon_end=1.0)
    agent = SarsaSpec(settings).build(seed=3)
    for _ in range(20):
        agent.q[:] = np.arange(4.0)                          # Q(s, a) = a in every state
        agent.begin_episode(CENTERED, greedy=False)
        state, action = agent.state, agent.act()
        if action == Action.DECLARE:
            continue
        agent.observe(0.0, CENTERED, False)
        # With α = 1, Q(s, a) becomes r + Q(s', a') = a', the action taken next.
        assert agent.q[state, action] == agent.act()


# AT24: agents keep the contract

@pytest.mark.parametrize("spec_kind", AGENT_KINDS)
def test_at24_a_greedy_episode_changes_nothing(spec_kind):
    agent = spec_kind(SPEC_AGENT_SETTINGS).build(seed=1)
    sound_environment = make_sound_environment()
    train(agent, sound_environment, 50)
    q_before = agent.q.copy()
    rng_before = agent.rng.bit_generator.state
    episodes_before = agent.n_training_episodes_begun
    for episode_idx in range(40):
        run_episode(agent, sound_environment, Split.VALIDATION, episode_idx, greedy=True)
    assert np.array_equal(agent.q, q_before)
    assert agent.rng.bit_generator.state == rng_before
    assert agent.n_training_episodes_begun == episodes_before


@pytest.mark.parametrize("spec_kind", AGENT_KINDS)
def test_at24_evaluating_during_training_changes_nothing_learned(spec_kind):
    without_evaluation = spec_kind(SPEC_AGENT_SETTINGS).build(seed=2)
    train(without_evaluation, make_sound_environment(), 2000)
    with_evaluation = spec_kind(SPEC_AGENT_SETTINGS).build(seed=2)
    train(with_evaluation, make_sound_environment(), 2000, evaluate_every=500)
    assert np.array_equal(without_evaluation.q, with_evaluation.q)


@pytest.mark.parametrize("spec_kind", AGENT_KINDS)
def test_at24_ties_go_to_the_lowest_action(spec_kind):
    agent = spec_kind(SPEC_AGENT_SETTINGS).build(seed=0)
    agent.begin_episode(CENTERED, greedy=True)
    assert agent.act() == Action.TURN_LEFT == 0
    agent.q[362] = [5.0, 7.0, 7.0, 1.0]
    assert agent.greedy_action(362) == Action.TURN_RIGHT


@pytest.mark.parametrize("spec_kind", AGENT_KINDS)
def test_at24_act_returns_an_int_from_0_to_3(spec_kind):
    agent = spec_kind(replace(SPEC_AGENT_SETTINGS, epsilon_start=1.0)).build(seed=4)
    sound_environment = make_sound_environment()
    seen = set()
    for episode_idx in range(200):
        reading = sound_environment.reset(Split.TRAIN, episode_idx)
        agent.begin_episode(reading, greedy=False)
        is_terminal = False
        while not is_terminal:
            action = agent.act()
            assert isinstance(action, int) and 0 <= action <= 3
            seen.add(int(action))
            reading, reward, is_terminal = sound_environment.step(action)
            agent.observe(reward, reading, is_terminal)
    assert seen == {0, 1, 2, 3}


@pytest.mark.parametrize("spec_kind", AGENT_KINDS)
def test_at24_bad_order_of_calls(spec_kind):
    agent = spec_kind(SPEC_AGENT_SETTINGS).build(seed=0)
    with pytest.raises(RuntimeError):
        agent.act()
    agent.begin_episode(CENTERED, greedy=True)
    agent.observe(999.0, None, True)
    with pytest.raises(RuntimeError):
        agent.act()


@pytest.mark.parametrize("spec_kind", AGENT_KINDS)
def test_schedules_advance_once_per_training_episode(spec_kind):
    settings = replace(SPEC_AGENT_SETTINGS, alpha_start=0.1, epsilon_start=0.3, decay_episodes=10)
    agent = spec_kind(settings).build(seed=0)
    sound_environment = make_sound_environment()
    train(agent, sound_environment, 5)
    assert agent.n_training_episodes_begun == 5
    # The fifth episode began after 4 others: 4/10 of the way down.
    assert agent.epsilon == pytest.approx(0.3 + (0.01 - 0.3) * 0.4)
    train(agent, sound_environment, 20)
    assert agent.alpha == pytest.approx(0.01)
    assert agent.epsilon == pytest.approx(0.01)


# AT25: saved policies round-trip exactly

@pytest.mark.parametrize("spec_kind", AGENT_KINDS)
def test_at25_saved_policy_round_trips(spec_kind, tmp_path):
    trained = spec_kind(SPEC_AGENT_SETTINGS).build(seed=5)
    train(trained, make_sound_environment(), 2000)
    trained.save_policy(tmp_path / "policy.npz")

    loaded = spec_kind(SPEC_AGENT_SETTINGS).build(seed=99)
    loaded.load_policy(tmp_path / "policy.npz")
    assert np.array_equal(loaded.q, trained.q) and loaded.q.dtype == np.float64
    assert all(loaded.greedy_action(state) == trained.greedy_action(state) for state in range(loaded.q.shape[0]))

    sound_environment = make_sound_environment()
    returns_trained = [run_episode(trained, sound_environment, Split.VALIDATION, i, greedy=True) for i in range(1120)]
    returns_loaded = [run_episode(loaded, sound_environment, Split.VALIDATION, i, greedy=True) for i in range(1120)]
    assert sum(returns_loaded) == sum(returns_trained)


@pytest.mark.parametrize("spec_kind", AGENT_KINDS)
def test_at25_a_policy_with_other_bin_edges_is_refused(spec_kind, tmp_path):
    spec_kind(SPEC_AGENT_SETTINGS).build(seed=0).save_policy(tmp_path / "policy.npz")
    other = spec_kind(replace(SPEC_AGENT_SETTINGS, ild_edge_db=2.0)).build(seed=0)
    with pytest.raises(ValueError, match="ild_edge_db"):
        other.load_policy(tmp_path / "policy.npz")


# AT3 items 1 and 3: the agent never changes the episodes

def episode_starts(agent, n_training_episodes):
    """The room, heading, and source at the start of every training and validation episode."""
    sound_environment = make_sound_environment(seed=7)
    starts = []
    for episode_idx in range(n_training_episodes):
        for split, greedy in ((Split.TRAIN, False), (Split.VALIDATION, True)):
            reading = sound_environment.reset(split, episode_idx)
            hidden_state = sound_environment.hidden_state()
            starts.append((split, hidden_state.room, hidden_state.heading_idx, hidden_state.source_idx, reading))
            agent.begin_episode(reading, greedy=greedy)
            is_terminal = False
            while not is_terminal:
                reading, reward, is_terminal = sound_environment.step(agent.act())
                agent.observe(reward, reading, is_terminal)
    return starts


def test_at3_different_agents_on_the_same_seed_face_the_same_episodes():
    cautious = SarsaSpec(replace(SPEC_AGENT_SETTINGS, epsilon_start=0.1)).build(seed=7)
    exploring = SarsaSpec(replace(SPEC_AGENT_SETTINGS, epsilon_start=0.3, alpha_start=0.1)).build(seed=7)
    assert episode_starts(cautious, 300) == episode_starts(exploring, 300)


def test_sarsa_spec_name():
    assert str(SPEC_SARSA) == "SARSA (α₀ = 0.01, ε₀ = 0.1)"
    assert isinstance(SPEC_SARSA.build(seed=0), SarsaAgent)
