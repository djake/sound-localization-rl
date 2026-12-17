"""E11, deep Sarsa: Sarsa with a small neural network in place of the Q table, 30 runs (spec §3.1, D75).

Compare it with E1. Both use the same environment, testbed and run seeds, so run i of each faces the
same training, validation and test episodes.

    uv run python -m soundloc.experiments.e11 --workers <worker processes>

Runs already finished are skipped, so it can be stopped and started again.
"""
import argparse

from soundloc.agents.deep_sarsa import DeepSarsaSettings, DeepSarsaSpec
from soundloc.experiments.e1 import SOUND_ENVIRONMENT, TESTBED
from soundloc.harness.experiment import Experiment
from soundloc.harness.experiments import do_experiments
from soundloc.harness.train import RUNS_DIR

# Independent runs, as in E1.
N_RUNS = 30

E11 = [
    Experiment(
        name="E11_deep_sarsa",
        agent=DeepSarsaSpec(DeepSarsaSettings(
            hidden_units=64,
            learning_rate=5e-4,
            learning_rate_end_factor=0.1,   # the learning rate ends at a tenth of its start, as in E1
            batch_size=64,
            buffer_size=100_000,
            learn_start=1_000,
            update_every=4,
            target_copy_every=2_000,
            epsilon_start=0.1,              # ε as in E1_alpha0.01_epsilon0.1
            epsilon_end=0.01,
            decay_episodes=200_000,
            gamma=1.0,
            reward_scale=1000.0,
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

    do_experiments(E11, workers=args.workers, runs_dir=RUNS_DIR)


if __name__ == "__main__":
    main()
