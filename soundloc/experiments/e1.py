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
from soundloc.harness.experiments import do_experiments
from soundloc.harness.stats import choose_setting
from soundloc.harness.train import RUNS_DIR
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
    # Training episodes per run. The learning curves level off well before this.
    training_episodes=400_000,
    # Training episodes between validation passes. There is also one pass before training.
    validate_every=5_000,
    # Greedy episodes per validation pass: 28 blocks of 40 starting directions, 7 blocks per
    # room. The best checkpoint is the pass with the highest mean return.
    validation_episodes=1_120,
    # Greedy episodes in each test room, played by the best checkpoint. Every room gets the
    # same episodes, so rooms can be compared pair by pair.
    test_episodes_per_room=20_000,
    # Of those, how many per room are logged step by step. The rest are logged as one summary
    # row each, which keeps a run at about 12 MB.
    trajectory_episodes=1_000,
    # Whether to run the test passes at all.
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
    parser.add_argument("--workers", type=int, required=True, help="worker processes; 8 on the laptop")
    args = parser.parse_args()

    do_experiments(E1, workers=args.workers, runs_dir=RUNS_DIR)
    print(f"Setting shown alone: {choose_setting(E1, runs_dir=RUNS_DIR).name}")


if __name__ == "__main__":
    main()
