"""E6, finer perception: SARSA with more, evenly spaced state bins and a higher listen count, at
two sizes, 30 runs each (spec §3.1, D63).

Compare them with E1_alpha0.01_epsilon0.1, the E1 setting they are based on, whose state has 660
values that can occur. Run i of each faces the same training, validation and test episodes. E1's bins say in advance which readings count as centered. These
bins only divide the range evenly, so the agent has to learn from its rewards when to declare.

    uv run python -m soundloc.experiments.e6 --workers <worker processes>

Runs already finished are skipped, so it can be stopped and started again.
"""
import argparse

from soundloc.agents.even_bins_state import EvenBinsState
from soundloc.agents.sarsa import SarsaSpec
from soundloc.agents.tabular_agent import EvenBinsAgentSettings
from soundloc.experiments.e1 import SOUND_ENVIRONMENT, TESTBED
from soundloc.harness.experiment import Experiment
from soundloc.harness.experiments import do_experiments
from soundloc.harness.train import RUNS_DIR

# Independent runs of each setting, as in E1.
N_RUNS = 30

# The learning settings are E1_alpha0.01_epsilon0.1's, and the rooms, noise, rewards and evaluation
# are E1's. Only the state differs, so the three can be compared as small, medium and large.
E6 = [
    # 1,890 states.
    Experiment(
        name="E6_medium_state",
        agent=SarsaSpec(EvenBinsAgentSettings(
            alpha_start=0.01,
            epsilon_start=0.1,
            decay_episodes=200_000,
            alpha_end_factor=0.1,
            epsilon_end=0.01,
            q_init=1000.0,
            state=EvenBinsState(
                n_itd_bins=9,               # each 40 µs wide
                itd_limit_us=180.0,         # means beyond ±180 µs go in the outermost bins
                n_ild_bins=5,               # each 1.4 dB wide
                ild_limit_db=3.5,
                n_previous_itd_bins=3,      # each 120 µs wide
                max_listens=5,              # the most listens the agent can count, not a limit on listening
            ),
        )),
        sound_environment=SOUND_ENVIRONMENT,
        testbed=TESTBED,
        n_runs=N_RUNS,
    ),
    # 13,365 states.
    Experiment(
        name="E6_large_state",
        agent=SarsaSpec(EvenBinsAgentSettings(
            alpha_start=0.01,
            epsilon_start=0.1,
            decay_episodes=200_000,
            alpha_end_factor=0.1,
            epsilon_end=0.01,
            q_init=1000.0,
            state=EvenBinsState(
                n_itd_bins=15,              # each 40 µs wide
                itd_limit_us=300.0,
                n_ild_bins=9,               # each 1.6 dB wide
                ild_limit_db=7.0,
                n_previous_itd_bins=5,      # each 120 µs wide
                max_listens=8,
            ),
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
