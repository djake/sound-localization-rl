"""E10, deep Sarsa: Sarsa with a neural network on continuous readings and E8's all-or-nothing reward,
at three settings, 3 runs each (spec §3.1, D67).

- E10_deep_sarsa starts with random actions only and ends at 5%, as is usual for deep Q-learning.
- E10_deep_sarsa_low_epsilon explores as the tabular Sarsa agent in E8 does, from 10% to 1%.
- E10_deep_sarsa_falling_learning_rate is the low_epsilon setting with a learning rate that falls to
  a tenth over the first 200,000 episodes, as the tabular agent's does. It was added after the other
  two learned but kept swinging late in training.

Each setting changes one thing from the one before. Sarsa learns the value of what it actually does, so how much it
explores changes what it learns. Run i faces the same training and validation episodes as run i of
E8. This is a first look to choose a setting, so it is scored on validation episodes only.

    uv run python -m soundloc.experiments.e10 --workers <worker processes>

Runs already finished are skipped, so it can be stopped and started again.
"""
import argparse

from soundloc.agents.deep_sarsa import DeepSarsaSettings, DeepSarsaSpec
from soundloc.experiments.e8 import SOUND_ENVIRONMENT
from soundloc.harness.experiment import Experiment, Testbed
from soundloc.harness.experiments import do_experiments
from soundloc.harness.train import RUNS_DIR

TESTBED = Testbed(
    training_episodes=400_000,
    validate_every=5_000,
    validation_episodes=1_120,
    test_episodes_per_room=20_000,
    test_episodes_logged_step_by_step=1_000,
    run_test=False,                         # True in E8; the rest is the same
)

N_RUNS = 3


def experiment(name: str, *, epsilon_start: float, epsilon_end: float, learning_rate_end_factor: float) -> Experiment:
    return Experiment(
        name=name,
        agent=DeepSarsaSpec(DeepSarsaSettings(
            hidden_units=64,
            learning_rate=5e-4,
            learning_rate_end_factor=learning_rate_end_factor,
            batch_size=64,
            buffer_size=100_000,
            learn_start=1_000,
            update_every=4,
            target_copy_every=2_000,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            decay_episodes=200_000,
            gamma=1.0,                      # no discount, as for the tabular agents
            reward_scale=1000.0,
            sees_action_count=False,
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        n_runs=N_RUNS,
    )


E10 = [
    experiment("E10_deep_sarsa", epsilon_start=1.0, epsilon_end=0.05, learning_rate_end_factor=1.0),
    experiment("E10_deep_sarsa_low_epsilon", epsilon_start=0.1, epsilon_end=0.01, learning_rate_end_factor=1.0),
    experiment("E10_deep_sarsa_falling_learning_rate", epsilon_start=0.1, epsilon_end=0.01, learning_rate_end_factor=0.1),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, required=True, help="how many runs to do at once, each in its own process")
    args = parser.parse_args()

    do_experiments(E10, workers=args.workers, runs_dir=RUNS_DIR)


if __name__ == "__main__":
    main()
