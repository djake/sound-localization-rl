"""Turn a speed.json into the cost of E2 at E1's budget. Writes projection.md next to it.

    uv run python spikes/dqn_compute/project_cost.py [--results results/<machine>]

Assumptions (stated in RESULTS.md):
- A DQN run has E1's budget: 400,000 training episodes with as many steps as the SARSA
  calibration run took, 81 validation passes of 1,120 episodes, and 80,000 test episodes, the
  greedy ones as long as SARSA's after training.
- Runs go on as many workers as the speed test's parallel part used, and each process runs slower
  by the slowdown that part measured (mean speed of the parallel processes against one alone).
  Wall time is that many runs at a time, in rounds.

The laptop's results/projection.md came from an earlier version of this script, which assumed a
2× slowdown on 8 workers (what E1 saw there) because the laptop's parallel test used only 5.
"""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=HERE / "results" / "machine_2", help="folder holding speed.json")
    args = parser.parse_args()

    speed = json.loads((args.results / "speed.json").read_text())
    sarsa = speed["sarsa"]
    train_steps = sarsa["training"]["steps"]
    greedy_len = sarsa["validation_after_training"]["steps"] / sarsa["validation_after_training"]["episodes"]
    greedy_episodes = 81 * 1_120 + 4 * 20_000
    greedy_steps = greedy_episodes * greedy_len

    par = speed["dqn_parallel"]
    workers = par["workers"]
    solo = next(r for r in speed["dqn_solo"] if r["hidden"] == par["hidden"] and r["update_every"] == par["update_every"])
    each = par["steps_per_second_each"]
    mean_parallel = sum(each) / len(each)
    slowdown = solo["training"]["steps_per_second"] / mean_parallel
    worst_slowdown = solo["training"]["steps_per_second"] / min(each)

    rows = []
    sarsa_minutes = (train_steps / sarsa["training"]["steps_per_second"] + greedy_steps / sarsa["validation_after_training"]["steps_per_second"]) / 60
    rows.append(("SARSA (E1, for reference)", sarsa_minutes))
    for r in speed["dqn_solo"]:
        minutes = (train_steps / r["training"]["steps_per_second"] + greedy_steps / r["validation"]["steps_per_second"]) / 60
        rows.append((f"DQN, 2×{r['hidden']} units, update every {r['update_every']} step{'s' if r['update_every'] > 1 else ''}", minutes))

    def wall_hours(per_run_min: float, n_runs: int) -> float:
        rounds = math.ceil(n_runs / workers)
        return rounds * per_run_min * slowdown / 60

    lines = [
        f"Per run: {train_steps:,} training steps (400,000 episodes) + {greedy_steps:,.0f} greedy steps "
        f"({greedy_episodes:,} validation and test episodes).",
        "",
        f"| Agent | One run, alone (min) | × SARSA | Core-hours, 30 runs | Wall time on {workers} workers: 10 runs | 30 runs | 4 settings × 30 runs |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, minutes in rows:
        lines.append(
            f"| {name} | {minutes:.1f} | {minutes / sarsa_minutes:.0f}× | {30 * minutes / 60:.1f} | "
            f"{wall_hours(minutes, 10):.1f} h | {wall_hours(minutes, 30):.1f} h | {wall_hours(minutes, 120):.1f} h |"
        )
    lines += [
        "",
        f"Slowdown measured with {workers} DQN processes at once: {solo['training']['steps_per_second']:,.0f} → "
        f"{mean_parallel:,.0f} steps/s each on average ({slowdown:.2f}×; slowest process {worst_slowdown:.2f}×). "
        f"Wall times above use the average.",
    ]
    text = "\n".join(lines) + "\n"
    (args.results / "projection.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
