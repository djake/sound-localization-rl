"""Deep Sarsa: its inputs, gradients and target, then AT24 (agents keep the contract) and AT25 (saved
policies round-trip), as for the tabular agents."""
from dataclasses import replace

import numpy as np
import pytest

from soundloc.agents.agent import AgentWithPolicy
from soundloc.agents.deep_sarsa import DeepSarsaSpec, FeatureBuilder, Network
from soundloc.environment import Action, Split
from soundloc.experiments.e8 import E8
from soundloc.experiments.e10 import E10
from soundloc.harness.episode import run_episode
from soundloc.sound_environment import FormulaFrontEnd, SoundEnvironment

# E10's settings, made small enough to learn within a short test.
DEEP_SARSA = DeepSarsaSpec(replace(
    E10[0].agent.settings, hidden_units=8, batch_size=16, buffer_size=500, learn_start=50, target_copy_every=100, decay_episodes=200,
))


def make_sound_environment():
    rooms = {"room": FormulaFrontEnd()}
    return SoundEnvironment(
        training_rooms=rooms, test_rooms=rooms, settings=replace(E8[0].sound_environment.settings, sigma_us=20), seed=7, eval_seed=11,
    )


def run_episodes(agent, split, n_episodes):
    sound_environment = make_sound_environment()
    return [
        run_episode(agent, sound_environment, split, i, greedy=split != Split.TRAIN, room=None, record_trajectory=False)
        for i in range(n_episodes)
    ]


def test_the_networks_inputs():
    builder = FeatureBuilder(sees_action_count=True)
    assert builder.reset((300.0, 10.0)) == pytest.approx([1, 1, 0, 0, 0, 0, 0])
    assert builder.update(Action.LISTEN, (0.0, 0.0)) == pytest.approx([0.5, 0.5, 0.2, 0, 0, 0, 0.02])
    # A turn starts the means and listens afresh, and remembers the previous heading's mean ITD.
    assert builder.update(Action.TURN_LEFT, (-300.0, 0.0)) == pytest.approx([-1, 0, 0, 0.5, 1, 0, 0.04])
    assert builder.update(Action.TURN_RIGHT, (0.0, 0.0)) == pytest.approx([0, 0, 0, -1, 0, 1, 0.06])
    assert len(FeatureBuilder(sees_action_count=False).reset((300.0, 10.0))) == 6


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    network = Network(n_inputs=6, hidden_units=8, rng=rng)
    features, actions = rng.normal(size=(5, 6)), np.array([0, 1, 2, 3, 0])
    # Errors on both the squared and the linear part of the Huber loss.
    targets = network.q_values(features)[np.arange(5), actions] + np.array([0.3, -0.5, 4.0, -4.0, 0.1])

    def loss():
        error = np.abs(network.q_values(features)[np.arange(5), actions] - targets)
        return np.mean(np.where(error <= 1, 0.5 * error ** 2, error - 0.5))

    for parameter, gradient in zip(network.parameters, network.gradients(features, actions, targets)):
        for i in np.ndindex(parameter.shape):
            value = parameter[i]
            parameter[i] = value + 1e-6
            above = loss()
            parameter[i] = value - 1e-6
            below = loss()
            parameter[i] = value
            assert gradient[i] == pytest.approx((above - below) / 2e-6, abs=1e-6)


def test_it_learns_toward_the_action_it_took_next():
    """One stored step, over and over: Q(s, a) goes to r + γ · Q(s', a'), and to r alone if the
    episode ended. The target network rates the actions 0.8, 0.3, 0.5 and 0 everywhere."""
    settings = replace(DEEP_SARSA.settings, gamma=0.5, learning_rate=0.01)
    features, next_features = np.full(6, 0.5), np.full(6, -0.5)
    for next_action, expected in ((Action.TURN_LEFT, 0.1 + 0.4), (Action.TURN_RIGHT, 0.1 + 0.15), (Action.LISTEN, 0.1 + 0.25), (None, 0.1)):
        agent = DeepSarsaSpec(settings).build(seed=0)
        agent.target_network.copy_from(
            [np.zeros_like(p) for p in agent.target_network.parameters[:-1]] + [np.array([0.8, 0.3, 0.5, 0.0])]
        )
        agent.buffer.add(
            features=features, action=Action.LISTEN, reward=0.1, next_features=None if next_action is None else next_features, next_action=next_action,
        )
        for _ in range(2000):
            agent._learn()
        assert agent.network.q_values(features)[Action.LISTEN] == pytest.approx(expected, abs=1e-3)


def test_deep_sarsa_stores_the_action_it_takes_next():
    agent = DEEP_SARSA.build(seed=3)
    run_episodes(agent, Split.TRAIN, 60)
    buffer = agent.buffer
    assert buffer.n_added == len(buffer)                          # nothing overwritten yet
    for i in range(len(buffer) - 1):
        if buffer.is_terminal[i]:
            assert buffer.next_actions[i] == -1
        else:
            assert buffer.next_actions[i] == buffer.actions[i + 1]


def test_at24_a_greedy_episode_changes_nothing():
    agent = DEEP_SARSA.build(seed=1)
    run_episodes(agent, Split.TRAIN, 100)
    assert agent.optimizer.n_updates > 0
    parameters_before = [parameter.copy() for parameter in agent.network.parameters]
    before = (agent.rng.bit_generator.state, agent.n_training_episodes_begun, agent.n_training_steps, agent.buffer.n_added, agent.optimizer.n_updates)
    run_episodes(agent, Split.VALIDATION, 40)
    assert all(np.array_equal(a, b) for a, b in zip(agent.network.parameters, parameters_before))
    assert (agent.rng.bit_generator.state, agent.n_training_episodes_begun, agent.n_training_steps, agent.buffer.n_added, agent.optimizer.n_updates) == before


@pytest.mark.parametrize("sees_action_count", [False, True])
def test_at25_saved_policy_round_trips(tmp_path, sees_action_count):
    spec = DeepSarsaSpec(replace(DEEP_SARSA.settings, sees_action_count=sees_action_count))
    trained = spec.build(seed=5)
    assert isinstance(trained, AgentWithPolicy)
    run_episodes(trained, Split.TRAIN, 100)
    trained.save_policy(tmp_path / "policy.npz")
    loaded = spec.build(seed=99)
    loaded.load_policy(tmp_path / "policy.npz")
    assert run_episodes(loaded, Split.VALIDATION, 120) == run_episodes(trained, Split.VALIDATION, 120)

    other = DeepSarsaSpec(replace(DEEP_SARSA.settings, sees_action_count=not sees_action_count)).build(seed=0)
    with pytest.raises(ValueError, match="sees_action_count"):
        other.load_policy(tmp_path / "policy.npz")


def test_the_learning_rate_falls_with_training_episodes():
    agent = DeepSarsaSpec(replace(DEEP_SARSA.settings, learning_rate=0.01, learning_rate_end_factor=0.1, decay_episodes=10)).build(seed=0)
    run_episodes(agent, Split.TRAIN, 5)
    # The fifth episode began after 4 others: 4/10 of the way from 0.01 to 0.001.
    assert agent.optimizer.learning_rate == pytest.approx(0.01 - 0.4 * 0.009)
    run_episodes(agent, Split.VALIDATION, 40)
    assert agent.optimizer.learning_rate == pytest.approx(0.01 - 0.4 * 0.009)
    run_episodes(agent, Split.TRAIN, 20)
    assert agent.optimizer.learning_rate == pytest.approx(0.001)


def test_each_e10_setting_changes_one_thing_toward_e8s_tabular_agent():
    tabular = E8[0].agent.settings
    usual, low_epsilon, falling_learning_rate = (e.agent.settings for e in E10)
    assert low_epsilon == replace(usual, epsilon_start=tabular.epsilon_start, epsilon_end=tabular.epsilon_end)
    assert falling_learning_rate == replace(low_epsilon, learning_rate_end_factor=tabular.alpha_end_factor)
    assert usual.decay_episodes == tabular.decay_episodes
    for e10_experiment in E10:
        assert e10_experiment.sound_environment == E8[0].sound_environment
        assert replace(e10_experiment.testbed, run_test=True) == E8[0].testbed
