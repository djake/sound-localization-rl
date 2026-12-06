"""E1, the main experiment: SARSA at four settings of the starting learning rate and starting
exploration rate, 30 seeds each (spec §3.1, §4.10).

Every setting is written out below, with no defaults, so this file is the whole description of
the experiment.

    uv run python -m soundloc.experiments.e1 --workers 8

About 42 s per run, so the 120 runs take roughly 15–25 minutes on 8 workers. Runs already
finished are skipped, so it can be stopped and started again.
"""
import argparse

from soundloc.agents.sarsa import SarsaSpec
from soundloc.agents.tabular_agent import TabularAgentSettings
from soundloc.harness.experiment import Experiment, Testbed
from soundloc.harness.experiments import DEFAULT_WORKERS, do_experiments
from soundloc.harness.stats import choose_setting
from soundloc.sound_environment import SoundEnvironmentSettings, SoundEnvironmentSpec

# Environment config: the same for every E1 run.
SOUND_ENVIRONMENT = SoundEnvironmentSpec(
    # One training room is drawn at random for each training episode.
    training_rooms=("t1__white50__kemar", "t2__white50__kemar", "t3__white50__kemar", "t4__white50__kemar"),
    # Each test room is scored on its own 20,000 episodes (D57: the training rooms).
    test_rooms=("t1__white50__kemar", "t2__white50__kemar", "t3__white50__kemar", "t4__white50__kemar"),
    settings=SoundEnvironmentSettings(
        sigma_us=80.0,                      # internal noise on each ITD reading (D60)
        ild_noise_ratio_db_per_us=0.025,    # σ_ILD = 0.025 · σ_ITD = 2.0 dB
        step_limit=50,                      # most actions per episode
        declare_scale=1000.0,               # reward for declaring while facing the source
        step_cost=1.0,                      # cost of every action
    ),
    # Validation and test episodes come from this seed, shared by every run.
    eval_seed=20261116,
)

# Testbed config: the same for every E1 run.
TESTBED = Testbed(
    training_episodes=400_000,
    validate_every=5_000,                   # and once before training
    validation_episodes=1_120,              # 28 blocks of 40 starting directions, 7 per room
    test_episodes_per_room=20_000,
    trajectory_episodes=1_000,              # test episodes per room logged step by step
    run_test=True,
)

SEEDS = tuple(range(30))

# Agent hyperparameters, one experiment per setting. Listed smaller learning rate first, then
# smaller ε: the tie-break order for the setting shown alone (spec harness.md §5).
E1 = [
    Experiment(
        name="E1_alpha0.01_epsilon0.1",
        agent=SarsaSpec(TabularAgentSettings(
            alpha_start=0.01,
            epsilon_start=0.1,
            decay_episodes=200_000,         # α and ε fall linearly over this many episodes
            alpha_end_factor=0.1,           # α ends at a tenth of its start
            epsilon_end=0.01,
            q_init=1000.0,                  # optimistic: the most an episode can return
            itd_center_edge_us=40.0,        # state bins (spec §4.4)
            itd_far_edge_us=260.0,
            ild_edge_db=1.0,
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        seeds=SEEDS,
    ),
    Experiment(
        name="E1_alpha0.01_epsilon0.3",
        agent=SarsaSpec(TabularAgentSettings(
            alpha_start=0.01,
            epsilon_start=0.3,
            decay_episodes=200_000,
            alpha_end_factor=0.1,
            epsilon_end=0.01,
            q_init=1000.0,
            itd_center_edge_us=40.0,
            itd_far_edge_us=260.0,
            ild_edge_db=1.0,
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        seeds=SEEDS,
    ),
    Experiment(
        name="E1_alpha0.1_epsilon0.1",
        agent=SarsaSpec(TabularAgentSettings(
            alpha_start=0.1,
            epsilon_start=0.1,
            decay_episodes=200_000,
            alpha_end_factor=0.1,
            epsilon_end=0.01,
            q_init=1000.0,
            itd_center_edge_us=40.0,
            itd_far_edge_us=260.0,
            ild_edge_db=1.0,
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        seeds=SEEDS,
    ),
    Experiment(
        name="E1_alpha0.1_epsilon0.3",
        agent=SarsaSpec(TabularAgentSettings(
            alpha_start=0.1,
            epsilon_start=0.3,
            decay_episodes=200_000,
            alpha_end_factor=0.1,
            epsilon_end=0.01,
            q_init=1000.0,
            itd_center_edge_us=40.0,
            itd_far_edge_us=260.0,
            ild_edge_db=1.0,
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        seeds=SEEDS,
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()

    do_experiments(E1, workers=args.workers)
    print(f"Setting shown alone: {choose_setting(E1).name}")


if __name__ == "__main__":
    main()
