"""E13, steadier deep Sarsa: E11's agent with a lower final learning rate, 10 runs (spec §3.1, D71).

E11's learning rate falls to 1/10 over the first 200,000 episodes. Some of its runs collapse after
that, and some end collapsed. Here it falls to 1/100 over the same episodes, then stays steady for
the other 200,000. Nothing else differs, and run i faces the same training and validation episodes
as run i of E11.

The aim is a good agent at the end of training, so it is judged on its last validation passes. This
only chooses a setting, so there is no test.

    uv run python -m soundloc.experiments.e13 --workers <worker processes>

Runs already finished are skipped, so it can be stopped and started again.
"""
import argparse

from soundloc.agents.deep_sarsa import DeepSarsaSettings, DeepSarsaSpec
from soundloc.experiments.e8 import SOUND_ENVIRONMENT
from soundloc.experiments.e10 import TESTBED
from soundloc.harness.experiment import Experiment
from soundloc.harness.experiments import do_experiments
from soundloc.harness.train import RUNS_DIR

N_RUNS = 10

E13 = [
    Experiment(
        name="E13_lower_learning_rate",
        agent=DeepSarsaSpec(DeepSarsaSettings(
            hidden_units=64,
            learning_rate=5e-4,
            learning_rate_end_factor=0.01,  # 0.1 in E11; the rest is the same
            batch_size=64,
            buffer_size=100_000,
            learn_start=1_000,
            update_every=4,
            target_copy_every=2_000,
            epsilon_start=0.1,
            epsilon_end=0.01,
            decay_episodes=200_000,
            gamma=1.0,
            reward_scale=1000.0,
            sees_action_count=False,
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

    do_experiments(E13, workers=args.workers, runs_dir=RUNS_DIR)


if __name__ == "__main__":
    main()
