"""E6, the bins: E1's SARSA agent with other ITD and ILD bins at the current heading, at three
settings, 30 runs each (spec §3.1, D63).

Compare them with E1_alpha0.01_epsilon0.1. Only itd_bin_edges_us and ild_bin_edges_db differ:

- E6_finer_bins keeps E1's edges and adds new ones.
- E6_finer_even_bins has as many bins as E6_finer_bins, evenly spaced.
- E6_even_bins has as many bins as E1, evenly spaced.

Run i of each faces the same training, validation and test episodes.

    uv run python -m soundloc.experiments.e6 --workers <worker processes>

Runs already finished are skipped, so it can be stopped and started again.
"""
import argparse

from soundloc.agents.sarsa import SarsaSpec
from soundloc.agents.tabular_agent import TabularAgentSettings
from soundloc.experiments.e1 import SOUND_ENVIRONMENT, TESTBED
from soundloc.harness.experiment import Experiment
from soundloc.harness.experiments import do_experiments
from soundloc.harness.train import RUNS_DIR

# Independent runs of each setting, as in E1.
N_RUNS = 30

E6 = [
    Experiment(
        name="E6_finer_bins",
        agent=SarsaSpec(TabularAgentSettings(
            alpha_start=0.01,
            epsilon_start=0.1,
            decay_episodes=200_000,
            alpha_end_factor=0.1,
            epsilon_end=0.01,
            q_init=1000.0,
            itd_bin_edges_us=(40.0, 100.0, 180.0, 260.0),     # 9 bins (5 in E1)
            ild_bin_edges_db=(1.0, 3.0),                      # 5 bins (3 in E1)
            previous_itd_bin_edges_us=(40.0, 260.0),          # 5 bins (5 in E1)
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        n_runs=N_RUNS,
    ),
    Experiment(
        name="E6_finer_even_bins",
        agent=SarsaSpec(TabularAgentSettings(
            alpha_start=0.01,
            epsilon_start=0.1,
            decay_episodes=200_000,
            alpha_end_factor=0.1,
            epsilon_end=0.01,
            q_init=1000.0,
            itd_bin_edges_us=(20.0, 60.0, 100.0, 140.0),      # 9 bins (5 in E1), 40 µs apart
            ild_bin_edges_db=(0.7, 2.1),                      # 5 bins (3 in E1), 1.4 dB apart
            previous_itd_bin_edges_us=(40.0, 260.0),          # 5 bins (5 in E1)
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        n_runs=N_RUNS,
    ),
    Experiment(
        name="E6_even_bins",
        agent=SarsaSpec(TabularAgentSettings(
            alpha_start=0.01,
            epsilon_start=0.1,
            decay_episodes=200_000,
            alpha_end_factor=0.1,
            epsilon_end=0.01,
            q_init=1000.0,
            itd_bin_edges_us=(40.0, 120.0),                   # 5 bins (5 in E1), 80 µs apart
            ild_bin_edges_db=(1.0,),                          # 3 bins (3 in E1), 2 dB apart
            previous_itd_bin_edges_us=(40.0, 260.0),          # 5 bins (5 in E1)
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

    do_experiments(E6, workers=args.workers, runs_dir=RUNS_DIR)


if __name__ == "__main__":
    main()
