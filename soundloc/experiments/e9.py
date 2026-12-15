"""E9, deep Q-learning: which fixes let it learn? DQN on continuous readings with E8's all-or-nothing
reward, at four settings, 3 runs each (spec §3.1, D66).

The settings turn Double DQN and the action count on and off, alone and together. Everything else is
the same. Run i faces the same training and validation episodes as run i of E8.

This is a first look to choose a setting, so it is scored on validation episodes only.

    uv run python -m soundloc.experiments.e9 --workers <worker processes>

Runs already finished are skipped, so it can be stopped and started again.
"""
import argparse

from soundloc.agents.dqn import DqnSettings, DqnSpec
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


def experiment(name: str, *, double_q: bool, sees_action_count: bool) -> Experiment:
    return Experiment(
        name=name,
        agent=DqnSpec(DqnSettings(
            hidden_units=64,
            learning_rate=5e-4,
            batch_size=64,
            buffer_size=100_000,
            learn_start=1_000,
            update_every=4,
            target_copy_every=2_000,
            epsilon_start=1.0,
            epsilon_end=0.05,
            decay_episodes=200_000,
            gamma=1.0,                      # no discount, as for SARSA
            reward_scale=1000.0,
            double_q=double_q,
            sees_action_count=sees_action_count,
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        n_runs=N_RUNS,
    )


E9 = [
    experiment("E9_dqn", double_q=False, sees_action_count=False),
    experiment("E9_dqn_double", double_q=True, sees_action_count=False),
    experiment("E9_dqn_count", double_q=False, sees_action_count=True),
    experiment("E9_dqn_double_count", double_q=True, sees_action_count=True),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, required=True, help="how many runs to do at once, each in its own process")
    args = parser.parse_args()

    do_experiments(E9, workers=args.workers, runs_dir=RUNS_DIR)


if __name__ == "__main__":
    main()
