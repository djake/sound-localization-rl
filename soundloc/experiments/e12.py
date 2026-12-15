"""E12, E1's bins with the all-or-nothing reward: tabular Sarsa, 30 runs (spec §3.1, D70).

It completes a two-by-two comparison of the bins and the reward:

                         partial credit                  all-or-nothing reward
    E1's bins            E1_alpha0.01_epsilon0.1         E12_e1_bins_all_or_nothing
    evenly spaced bins   E6_even_bins                    E8_all_or_nothing

Only itd_bin_edges_us differs from E8, and only the reward from E1. Run i of all four faces the same
training, validation and test episodes.

    uv run python -m soundloc.experiments.e12 --workers <worker processes>

Runs already finished are skipped, so it can be stopped and started again.
"""
import argparse

from soundloc.agents.sarsa import SarsaSpec
from soundloc.agents.tabular_agent import TabularAgentSettings
from soundloc.experiments.e1 import TESTBED
from soundloc.experiments.e8 import SOUND_ENVIRONMENT
from soundloc.harness.experiment import Experiment
from soundloc.harness.experiments import do_experiments
from soundloc.harness.train import RUNS_DIR

# Independent runs, as in E8.
N_RUNS = 30

E12 = [
    Experiment(
        name="E12_e1_bins_all_or_nothing",
        agent=SarsaSpec(TabularAgentSettings(
            alpha_start=0.01,
            epsilon_start=0.1,
            decay_episodes=200_000,
            alpha_end_factor=0.1,
            epsilon_end=0.01,
            q_init=1000.0,
            itd_bin_edges_us=(40.0, 260.0),                   # 5 bins; ±40 and ±120 in E8
            ild_bin_edges_db=(1.0,),                          # 3 bins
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

    do_experiments(E12, workers=args.workers, runs_dir=RUNS_DIR)


if __name__ == "__main__":
    main()
