"""AT34: the even-bins state matches its definition, and E6 uses it as intended (D63)."""
from dataclasses import replace

import pytest

from soundloc.agents.even_bins_state import EvenBinsState, EvenBinsStateBuilder, even_bin
from soundloc.agents.sarsa import SarsaSpec
from soundloc.agents.tabular_agent import EvenBinsAgentSettings
from soundloc.environment import Action
from soundloc.experiments.e1 import E1
from soundloc.experiments.e6 import E6

# Small enough to enumerate: ITD bins 100 µs wide and ILD bins 2 dB wide.
SMALL = EvenBinsState(
    n_itd_bins=5, itd_limit_us=250.0, n_ild_bins=3, ild_limit_db=3.0, n_previous_itd_bins=3, max_listens=2,
)
ITD_VALUES = (-200.0, -100.0, 0.0, 100.0, 200.0)
ILD_VALUES = (-2.0, 0.0, 2.0)
TURNS = (Action.TURN_LEFT, Action.TURN_RIGHT)


def test_at34_bins_are_even_and_the_outermost_take_everything_beyond():
    assert [even_bin(value, n_bins=5, limit=250.0) for value in ITD_VALUES] == [0, 1, 2, 3, 4]
    assert even_bin(-51.0, n_bins=5, limit=250.0) == 1
    assert even_bin(-49.0, n_bins=5, limit=250.0) == even_bin(49.0, n_bins=5, limit=250.0) == 2
    assert even_bin(51.0, n_bins=5, limit=250.0) == 3
    assert even_bin(-9999.0, n_bins=5, limit=250.0) == 0
    assert even_bin(250.0, n_bins=5, limit=250.0) == even_bin(9999.0, n_bins=5, limit=250.0) == 4


def test_at34_every_situation_has_its_own_state_and_every_state_can_occur():
    states = []
    for previous in (None, *((turn, itd_us) for turn in TURNS for itd_us in (-200.0, 0.0, 200.0))):
        for itd_us in ITD_VALUES:
            for ild_db in ILD_VALUES:
                for n_listens in range(SMALL.max_listens + 1):
                    state_builder = EvenBinsStateBuilder(SMALL)
                    if previous is None:
                        state = state_builder.reset((itd_us, ild_db))
                    else:
                        turn, previous_itd_us = previous
                        state_builder.reset((previous_itd_us, 0.0))
                        state = state_builder.update(turn, (itd_us, ild_db))
                    for _ in range(n_listens):
                        state = state_builder.update(Action.LISTEN, (itd_us, ild_db))
                    states.append(state)
    assert sorted(states) == list(range(SMALL.n_states))


def test_at34_the_listen_count_stops_but_the_means_keep_updating():
    state_builder = EvenBinsStateBuilder(SMALL)
    state_builder.reset((0.0, 0.0))
    for _ in range(SMALL.max_listens):
        at_the_cap = state_builder.update(Action.LISTEN, (0.0, 0.0))
    assert state_builder.update(Action.LISTEN, (0.0, 0.0)) == at_the_cap
    # Four readings of 0 and one of 500 µs average 100 µs: one bin to the left.
    assert state_builder.update(Action.LISTEN, (500.0, 0.0)) == at_the_cap + 1
    assert state_builder.listens == SMALL.max_listens


def test_at34_a_turn_remembers_the_mean_before_it_and_starts_afresh():
    averaged, direct = EvenBinsStateBuilder(SMALL), EvenBinsStateBuilder(SMALL)
    averaged.reset((400.0, 0.0))
    averaged.update(Action.LISTEN, (-400.0, 0.0))          # mean 0
    direct.reset((0.0, 0.0))
    arrival = (100.0, 2.0)
    assert averaged.update(Action.TURN_LEFT, arrival) == direct.update(Action.TURN_LEFT, arrival)
    assert averaged.mean_itd_us == 100.0 and averaged.listens == 0


def test_at34_declare_is_not_an_update():
    state_builder = EvenBinsStateBuilder(SMALL)
    state_builder.reset((0.0, 0.0))
    with pytest.raises(ValueError):
        state_builder.update(Action.DECLARE, (0.0, 0.0))


def test_at34_bad_settings():
    for bad in (dict(n_itd_bins=0), dict(itd_limit_us=0.0), dict(ild_limit_db=-1.0), dict(max_listens=-1)):
        with pytest.raises(ValueError):
            replace(SMALL, **bad)


def test_at34_a_policy_is_refused_by_an_agent_with_another_state(tmp_path):
    even_bins, e1 = E6[0].agent, E1[0].agent
    assert isinstance(even_bins.settings, EvenBinsAgentSettings)
    even_bins.build(seed=0).save_policy(tmp_path / "even_bins.npz")
    even_bins.build(seed=1).load_policy(tmp_path / "even_bins.npz")

    with pytest.raises(ValueError, match="even_bins"):
        e1.build(seed=0).load_policy(tmp_path / "even_bins.npz")
    # The same table size, but bins of another width.
    wider = replace(even_bins.settings, state=replace(even_bins.settings.state, itd_limit_us=600.0))
    with pytest.raises(ValueError, match="state"):
        SarsaSpec(wider).build(seed=0).load_policy(tmp_path / "even_bins.npz")


def test_e6_differs_from_e1s_best_setting_only_in_the_state():
    e1 = E1[0]
    for e6 in E6:
        assert e6.sound_environment == e1.sound_environment
        assert e6.testbed == e1.testbed
        assert e6.n_runs == e1.n_runs
        for name in ("alpha_start", "epsilon_start", "decay_episodes", "alpha_end_factor", "epsilon_end", "q_init"):
            assert getattr(e6.agent.settings, name) == getattr(e1.agent.settings, name), name


def test_e6_state_sizes():
    assert [e6.agent.settings.state.n_states for e6 in E6] == [1_890, 13_365]
