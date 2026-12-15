"""E7, longer training: E6's two evenly spaced settings trained for 1,200,000 episodes instead of
400,000, 30 runs each (spec §3.1, D64).

Compare E7_even_bins with E6_even_bins, and E7_finer_even_bins with E6_finer_even_bins. Only
training_episodes differs, so the first 400,000 training episodes of run i are the same in both.

    uv run python -m soundloc.experiments.e7 --workers <worker processes>

Runs already finished are skipped, so it can be stopped and started again.
"""
import argparse

from soundloc.agents.sarsa import SarsaSpec
from soundloc.agents.tabular_agent import TabularAgentSettings
from soundloc.experiments.e1 import SOUND_ENVIRONMENT
from soundloc.harness.experiment import Experiment, Testbed
from soundloc.harness.experiments import do_experiments
from soundloc.harness.train import RUNS_DIR

TESTBED = Testbed(
    training_episodes=1_200_000,            # 400,000 in E1 and E6; the rest is the same
    validate_every=5_000,
    validation_episodes=1_120,
    test_episodes_per_room=20_000,
    test_episodes_logged_step_by_step=1_000,
    run_test=True,
)

# Independent runs of each setting, as in E6.
N_RUNS = 30

E7 = [
    Experiment(
        name="E7_even_bins",
        agent=SarsaSpec(TabularAgentSettings(
            alpha_start=0.01,
            epsilon_start=0.1,
            decay_episodes=200_000,         # as in E6, so only the training after that is longer
            alpha_end_factor=0.1,
            epsilon_end=0.01,
            q_init=1000.0,
            itd_bin_edges_us=(40.0, 120.0),                   # 5 bins
            ild_bin_edges_db=(1.0,),                          # 3 bins
            previous_itd_bin_edges_us=(40.0, 260.0),          # 5 bins
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        n_runs=N_RUNS,
    ),
    Experiment(
        name="E7_finer_even_bins",
        agent=SarsaSpec(TabularAgentSettings(
            alpha_start=0.01,
            epsilon_start=0.1,
            decay_episodes=200_000,         # as in E6, so only the training after that is longer
            alpha_end_factor=0.1,
            epsilon_end=0.01,
            q_init=1000.0,
            itd_bin_edges_us=(20.0, 60.0, 100.0, 140.0),      # 9 bins
            ild_bin_edges_db=(0.7, 2.1),                      # 5 bins
            previous_itd_bin_edges_us=(40.0, 260.0),          # 5 bins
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

    do_experiments(E7, workers=args.workers, runs_dir=RUNS_DIR)


if __name__ == "__main__":
    main()
