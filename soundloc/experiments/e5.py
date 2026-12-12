"""E5, the second algorithm: Q-learning at E1's four settings, 30 runs each (spec §3.1, D62).

    uv run python -m soundloc.experiments.e5 --workers <worker processes>

Everything except the algorithm is E1's, taken from E1 itself rather than written out again: the
agent settings, the environment, the testbed, and the number of runs. Run i of each setting has
the same seed as E1's run i of the same setting, so it faces the same training, validation and
test episodes, and the two algorithms can be compared run by run. SARSA stays the featured agent;
E5 is for the comparison.

Runs already finished are skipped, so it can be stopped and started again.
"""
import argparse

from soundloc.agents.q_learning import QLearningSpec
from soundloc.experiments.e1 import E1
from soundloc.harness.experiment import Experiment
from soundloc.harness.experiments import do_experiments
from soundloc.harness.train import RUNS_DIR

# One experiment per E1 setting, in E1's order, named like E1's with E5 in place of E1.
E5 = [
    Experiment(
        name=e1_experiment.name.replace("E1_", "E5_", 1),
        agent=QLearningSpec(e1_experiment.agent.settings),
        sound_environment=e1_experiment.sound_environment,
        testbed=e1_experiment.testbed,
        n_runs=e1_experiment.n_runs,
    )
    for e1_experiment in E1
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, required=True, help="how many runs to do at once, each in its own process")
    args = parser.parse_args()

    do_experiments(E5, workers=args.workers, runs_dir=RUNS_DIR)


if __name__ == "__main__":
    main()
