"""E8, an all-or-nothing reward: E6's evenly spaced 5 / 3 bins, with no reward for declaring at a
wrong heading, 30 runs (spec §3.1, D65).

Compare it with E6_even_bins. Only partial_credit differs. Run i of each faces the same training,
validation and test episodes. Completion and actions can be compared between them; return can't,
because the same behavior earns a different return.

    uv run python -m soundloc.experiments.e8 --workers <worker processes>

Runs already finished are skipped, so it can be stopped and started again.
"""
import argparse

from soundloc.agents.sarsa import SarsaSpec
from soundloc.agents.tabular_agent import TabularAgentSettings
from soundloc.experiments.e1 import TESTBED
from soundloc.harness.experiment import Experiment
from soundloc.harness.experiments import do_experiments
from soundloc.harness.train import RUNS_DIR
from soundloc.sound_environment import SoundEnvironmentSettings, SoundEnvironmentSpec

SOUND_ENVIRONMENT = SoundEnvironmentSpec(
    training_rooms=("t1__white50__kemar", "t2__white50__kemar", "t3__white50__kemar", "t4__white50__kemar"),
    test_rooms=("t1__white50__kemar", "t2__white50__kemar", "t3__white50__kemar", "t4__white50__kemar"),
    settings=SoundEnvironmentSettings(
        sigma_us=80.0,
        ild_noise_ratio_db_per_us=0.025,
        step_limit=50,
        declare_scale=1000.0,
        partial_credit=False,               # True in E1 and E6; the rest is the same
        step_cost=1.0,
    ),
    eval_seed=20261116,
)

# Independent runs, as in E6.
N_RUNS = 30

E8 = [
    Experiment(
        name="E8_all_or_nothing",
        agent=SarsaSpec(TabularAgentSettings(
            alpha_start=0.01,
            epsilon_start=0.1,
            decay_episodes=200_000,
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
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, required=True, help="how many runs to do at once, each in its own process")
    args = parser.parse_args()

    do_experiments(E8, workers=args.workers, runs_dir=RUNS_DIR)


if __name__ == "__main__":
    main()
