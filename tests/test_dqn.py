"""DQN: its inputs, gradients and targets, then AT24 (agents keep the contract) and AT25 (saved
policies round-trip), as for the tabular agents."""
from dataclasses import replace

import numpy as np
import pytest

from soundloc.agents.agent import AgentWithPolicy
from soundloc.agents.dqn import DqnSpec, FeatureBuilder, Network
from soundloc.environment import Action, Split
from soundloc.experiments.e8 import E8
from soundloc.experiments.e9 import E9
from soundloc.harness.episode import run_episode
from soundloc.sound_environment import FormulaFrontEnd, SoundEnvironment

# E9's settings, made small enough to learn within a short test.
SETTINGS = replace(E9[0].agent.settings, hidden_units=8, batch_size=16, buffer_size=500, learn_start=50, target_copy_every=100, decay_episodes=200)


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


@pytest.mark.parametrize(("double_q", "expected"), [(False, [10.0, 10 + 0.5 * 8]), (True, [10.0, 10 + 0.5 * 3])])
def test_targets_by_hand(double_q, expected):
    agent = DqnSpec(replace(SETTINGS, double_q=double_q, gamma=0.5)).build(seed=0)
    # Make each network give the same Q values everywhere, set by its output biases.
    for network, q_values in ((agent.network, [0, 9, 0, 0]), (agent.target_network, [8, 3, 0, 0])):
        network.copy_from([np.zeros_like(p) for p in network.parameters[:-1]] + [np.array(q_values, float)])
    targets = agent._targets(rewards=np.array([10.0, 10.0]), next_features=np.zeros((2, 6)), is_terminal=np.array([True, False]))
    # The target network rates action 0 at 8 and action 1 at 3. The trained network prefers action 1.
    assert targets == pytest.approx(expected)


def test_at24_a_greedy_episode_changes_nothing():
    agent = DqnSpec(SETTINGS).build(seed=1)
    run_episodes(agent, Split.TRAIN, 100)
    assert agent.optimizer.n_updates > 0
    parameters_before = [parameter.copy() for parameter in agent.network.parameters]
    before = (agent.rng.bit_generator.state, agent.n_training_episodes_begun, agent.n_training_steps, agent.buffer.n_added, agent.optimizer.n_updates)
    run_episodes(agent, Split.VALIDATION, 40)
    assert all(np.array_equal(a, b) for a, b in zip(agent.network.parameters, parameters_before))
    assert (agent.rng.bit_generator.state, agent.n_training_episodes_begun, agent.n_training_steps, agent.buffer.n_added, agent.optimizer.n_updates) == before


@pytest.mark.parametrize("sees_action_count", [False, True])
def test_at25_saved_policy_round_trips(tmp_path, sees_action_count):
    spec = DqnSpec(replace(SETTINGS, sees_action_count=sees_action_count))
    trained = spec.build(seed=5)
    assert isinstance(trained, AgentWithPolicy)
    run_episodes(trained, Split.TRAIN, 100)
    trained.save_policy(tmp_path / "policy.npz")
    loaded = spec.build(seed=99)
    loaded.load_policy(tmp_path / "policy.npz")
    assert run_episodes(loaded, Split.VALIDATION, 120) == run_episodes(trained, Split.VALIDATION, 120)

    other = DqnSpec(replace(SETTINGS, sees_action_count=not sees_action_count)).build(seed=0)
    with pytest.raises(ValueError, match="sees_action_count"):
        other.load_policy(tmp_path / "policy.npz")


def test_e9_settings_differ_only_in_the_two_fixes():
    settings = [e.agent.settings for e in E9]
    assert [(s.double_q, s.sees_action_count) for s in settings] == [(False, False), (True, False), (False, True), (True, True)]
    assert len({replace(s, double_q=False, sees_action_count=False) for s in settings}) == 1
    for e9_experiment in E9:
        assert e9_experiment.sound_environment == E8[0].sound_environment
        assert replace(e9_experiment.testbed, run_test=True) == E8[0].testbed
