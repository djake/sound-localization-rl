"""E1, the main experiment: SARSA at four settings, 30 seeds each (spec §3.1, §4.10).

Every other setting is the spec's default: trained on the four training rooms T1–T4, σ_ITD =
80 µs, 400,000 training episodes, validated every 5,000, and tested on 20,000 episodes in each
training room.

    uv run python -m soundloc.experiments.e1 --workers 8

About 42 s per run, so the 120 runs take roughly 15–25 minutes on 8 workers. Runs already
finished are skipped, so it can be stopped and started again.
"""
import argparse

from soundloc.agents.sarsa import SarsaSpec
from soundloc.agents.tabular_agent import TabularAgentSettings
from soundloc.harness.experiment import Experiment
from soundloc.harness.experiments import DEFAULT_WORKERS, do_experiments
from soundloc.harness.stats import choose_setting

# Listed smaller learning rate first, then smaller ε: the tie-break order for the setting shown
# alone (spec harness.md §5).
E1 = [
    Experiment(
        name=f"E1_alpha{alpha}_epsilon{epsilon}",
        agent=SarsaSpec(TabularAgentSettings(alpha_start=alpha, epsilon_start=epsilon)),
    )
    for alpha in (0.01, 0.1)
    for epsilon in (0.1, 0.3)
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()

    do_experiments(E1, workers=args.workers)
    print(f"Setting shown alone: {choose_setting(E1).name}")


if __name__ == "__main__":
    main()
