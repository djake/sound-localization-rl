"""The network agents, DQN and deep Sarsa: their inputs, gradients and targets, then AT24 (agents keep
the contract) and AT25 (saved policies round-trip), as for the tabular agents."""
from dataclasses import replace

import numpy as np
import pytest

from soundloc.agents.agent import AgentWithPolicy
from soundloc.agents.deep_sarsa import DeepSarsaSpec
from soundloc.agents.dqn import DqnSpec
from soundloc.agents.network_agent import FeatureBuilder, Network, NetworkAgentSettings
from soundloc.environment import Action, Split
from soundloc.experiments.e8 import E8
from soundloc.experiments.e9 import E9
from soundloc.experiments.e10 import E10
from soundloc.harness.episode import run_episode
from soundloc.sound_environment import FormulaFrontEnd, SoundEnvironment

# E9's and E10's settings, made small enough to learn within a short test.
SMALL = dict(hidden_units=8, batch_size=16, buffer_size=500, learn_start=50, target_copy_every=100, decay_episodes=200)
DQN = DqnSpec(replace(E9[0].agent.settings, **SMALL))
DEEP_SARSA = DeepSarsaSpec(replace(E10[0].agent.settings, **SMALL))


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


def test_next_values_by_hand():
    """The target network rates action 0 at 8, action 1 at 3 and action 2 at 5. The network being
    trained prefers action 1."""
    def next_value(spec, next_action):
        agent = spec.build(seed=0)
        # Make each network give the same Q values everywhere, set by its output biases.
        for network, q_values in ((agent.network, [0, 9, 0, 0]), (agent.target_network, [8, 3, 5, 0])):
            network.copy_from([np.zeros_like(p) for p in network.parameters[:-1]] + [np.array(q_values, float)])
        (value,) = agent._next_values(next_features=np.zeros((1, 6)), next_actions=np.array([next_action]))
        return value

    double_dqn = DqnSpec(replace(DQN.settings, double_q=True))
    for next_action, sarsa_value in ((0, 8), (1, 3), (2, 5)):
        assert next_value(DQN, next_action) == 8                  # the target network's best
        assert next_value(double_dqn, next_action) == 3           # the trained network's pick
        assert next_value(DEEP_SARSA, next_action) == sarsa_value  # the action actually taken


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


@pytest.mark.parametrize("spec", [DQN, DEEP_SARSA], ids=str)
def test_at24_a_greedy_episode_changes_nothing(spec):
    agent = spec.build(seed=1)
    run_episodes(agent, Split.TRAIN, 100)
    assert agent.optimizer.n_updates > 0
    parameters_before = [parameter.copy() for parameter in agent.network.parameters]
    before = (agent.rng.bit_generator.state, agent.n_training_episodes_begun, agent.n_training_steps, agent.buffer.n_added, agent.optimizer.n_updates)
    run_episodes(agent, Split.VALIDATION, 40)
    assert all(np.array_equal(a, b) for a, b in zip(agent.network.parameters, parameters_before))
    assert (agent.rng.bit_generator.state, agent.n_training_episodes_begun, agent.n_training_steps, agent.buffer.n_added, agent.optimizer.n_updates) == before


@pytest.mark.parametrize("sees_action_count", [False, True])
@pytest.mark.parametrize("base", [DQN, DEEP_SARSA], ids=str)
def test_at25_saved_policy_round_trips(tmp_path, base, sees_action_count):
    spec = replace(base, settings=replace(base.settings, sees_action_count=sees_action_count))
    trained = spec.build(seed=5)
    assert isinstance(trained, AgentWithPolicy)
    run_episodes(trained, Split.TRAIN, 100)
    trained.save_policy(tmp_path / "policy.npz")
    loaded = spec.build(seed=99)
    loaded.load_policy(tmp_path / "policy.npz")
    assert run_episodes(loaded, Split.VALIDATION, 120) == run_episodes(trained, Split.VALIDATION, 120)

    other = replace(base, settings=replace(base.settings, sees_action_count=not sees_action_count)).build(seed=0)
    with pytest.raises(ValueError, match="sees_action_count"):
        other.load_policy(tmp_path / "policy.npz")


def test_e9_settings_differ_only_in_the_two_fixes():
    settings = [e.agent.settings for e in E9]
    assert [(s.double_q, s.sees_action_count) for s in settings] == [(False, False), (True, False), (False, True), (True, True)]
    assert len({replace(s, double_q=False, sees_action_count=False) for s in settings}) == 1
    for e9_experiment in E9:
        assert e9_experiment.sound_environment == E8[0].sound_environment
        assert replace(e9_experiment.testbed, run_test=True) == E8[0].testbed


def test_e10_differs_from_e9s_plain_dqn_only_in_the_learning_rule_and_from_e8_in_exploration():
    plain_dqn, as_e9, as_e8 = E9[0], E10[0], E10[1]
    shared = {name: getattr(plain_dqn.agent.settings, name) for name in NetworkAgentSettings.__dataclass_fields__}
    assert as_e9.agent.settings == NetworkAgentSettings(**shared)
    tabular = E8[0].agent.settings
    assert as_e8.agent.settings == replace(
        as_e9.agent.settings, epsilon_start=tabular.epsilon_start, epsilon_end=tabular.epsilon_end, decay_episodes=tabular.decay_episodes,
    )
    for e10_experiment in E10:
        assert replace(e10_experiment, name=plain_dqn.name, agent=plain_dqn.agent) == plain_dqn
