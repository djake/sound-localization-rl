"""E1, the main experiment: SARSA at four settings of the starting learning rate and starting
exploration rate, 30 runs each (spec §3.1, §4.10).

Every setting is written out below, with no defaults, so this file is the whole description of
the experiment.

    uv run python -m soundloc.experiments.e1 --workers <worker processes>

Runs already finished are skipped, so it can be stopped and started again. Each run records how
long it took in its summary.json.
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
    # Rooms the best checkpoint is tested in. The agent never trains or validates in them.
    test_rooms=("ho1__white50__kemar", "ho2__white50__kemar", "ho3__white50__kemar", "ho4__white50__kemar"),
    settings=SoundEnvironmentSettings(
        sigma_us=80.0,                      # internal noise on each ITD reading (D60)
        ild_noise_ratio_db_per_us=0.025,    # σ_ILD = 0.025 · σ_ITD = 2.0 dB
        step_limit=50,                      # most actions per episode
        declare_scale=1000.0,               # reward for declaring while facing the source; any other heading earns 0
        step_cost=1.0,                      # cost of every action
    ),
    # Validation and test episodes come from this seed, shared by every run.
    eval_seed=20261116,
)

# Testbed config: the same for every E1 run.
TESTBED = Testbed(
    # Training episodes per run.
    training_episodes=400_000,
    # Training episodes between validation passes. There is also one pass before training.
    validate_every=5_000,
    # Greedy episodes per validation pass: 28 blocks of 40 starting directions, 7 blocks per
    # room. The pass with the highest mean return is the run's best checkpoint.
    validation_episodes=1_120,
    # Greedy episodes in each test room, played by the best checkpoint.
    test_episodes_per_room=20_000,
    # Of those, how many per room are logged step by step. The rest are logged as one summary
    # row each.
    test_episodes_logged_step_by_step=1_000,
    # Whether to run the test passes at all.
    run_test=True,
)

# Independent runs of each setting.
N_RUNS = 30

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
            q_init=1000.0,                  # starting value of every Q entry
            # State bins (spec §4.4). ITD's first edge is about half the ITD change from one turn
            # (86 µs), and the bins between the edges are all 80 µs wide. The ILD edge is half of
            # ILD's one-turn change (2.08 dB), rounded.
            itd_bin_edges_us=(40.0, 120.0),                   # 5 bins
            ild_bin_edges_db=(1.0,),                          # 3 bins
            # For the mean ITD at the previous heading. The far edge separates sources off to the
            # side from those nearly ahead or behind.
            previous_itd_bin_edges_us=(40.0, 260.0),          # 5 bins
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        n_runs=N_RUNS,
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
            itd_bin_edges_us=(40.0, 120.0),
            ild_bin_edges_db=(1.0,),
            previous_itd_bin_edges_us=(40.0, 260.0),
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        n_runs=N_RUNS,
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
            itd_bin_edges_us=(40.0, 120.0),
            ild_bin_edges_db=(1.0,),
            previous_itd_bin_edges_us=(40.0, 260.0),
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        n_runs=N_RUNS,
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
            itd_bin_edges_us=(40.0, 120.0),
            ild_bin_edges_db=(1.0,),
            previous_itd_bin_edges_us=(40.0, 260.0),
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        n_runs=N_RUNS,
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, required=True, help="how many runs to do at once, each in its own process")
    args = parser.parse_args()

    do_experiments(E1, workers=args.workers, runs_dir=RUNS_DIR)
    print(f"Setting shown alone: {choose_setting(E1, runs_dir=RUNS_DIR).name}")


if __name__ == "__main__":
    main()
