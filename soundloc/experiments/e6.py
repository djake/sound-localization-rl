"""E6, finer bins: E1's SARSA agent with more ITD and ILD bins at the current heading, 30 runs (spec
§3.1, D63).

Compare it with E1_alpha0.01_epsilon0.1. Only itd_edges_us and ild_edges_db differ: E6 keeps E1's
edges and adds new ones between and beyond them, so it can tell apart every reading E1 can, and
more. Run i of each faces the same training, validation and test episodes.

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

# Independent runs, as in E1.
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
            itd_edges_us=(40.0, 100.0, 180.0, 260.0),   # 9 bins; E1 has 40 and 260
            ild_edges_db=(1.0, 3.0),                    # 5 bins; E1 has 1
            previous_itd_edges_us=(40.0, 260.0),        # 5 bins, as in E1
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
