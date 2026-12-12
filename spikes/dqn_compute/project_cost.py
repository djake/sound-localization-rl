"""Turn results/speed.json into the cost of E2 at E1's budget. Writes results/projection.md.

    uv run python spikes/dqn_compute/project_cost.py

Assumptions (stated in RESULTS.md):
- A DQN run has E1's budget: 400,000 training episodes with as many steps as the SARSA
  calibration run took, 81 validation passes of 1,120 episodes, and 80,000 test episodes, the
  greedy ones as long as SARSA's after training.
- On 8 workers each process runs at half its solo speed: E1's own runs averaged 75,000 SARSA
  steps/s on 8 workers against 148,000 solo today. The 5-process DQN test slowed by about 1.6×.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
WORKERS = 8
SLOWDOWN_ON_8_WORKERS = 2.0


def main() -> None:
    speed = json.loads((HERE / "results" / "speed.json").read_text())
    sarsa = speed["sarsa"]
    train_steps = sarsa["training"]["steps"]
    greedy_len = sarsa["validation_after_training"]["steps"] / sarsa["validation_after_training"]["episodes"]
    greedy_episodes = 81 * 1_120 + 4 * 20_000
    greedy_steps = greedy_episodes * greedy_len

    rows = []
    sarsa_minutes = (train_steps / sarsa["training"]["steps_per_second"] + greedy_steps / sarsa["validation_after_training"]["steps_per_second"]) / 60
    rows.append(("SARSA (E1, for reference)", sarsa_minutes))
    for r in speed["dqn_solo"]:
        minutes = (train_steps / r["training"]["steps_per_second"] + greedy_steps / r["validation"]["steps_per_second"]) / 60
        rows.append((f"DQN, 2×{r['hidden']} units, update every {r['update_every']} step{'s' if r['update_every'] > 1 else ''}", minutes))

    def wall_hours(per_run_min: float, n_runs: int) -> float:
        rounds = math.ceil(n_runs / WORKERS)
        return rounds * per_run_min * SLOWDOWN_ON_8_WORKERS / 60

    lines = [
        f"Per run: {train_steps:,} training steps (400,000 episodes) + {greedy_steps:,.0f} greedy steps "
        f"({greedy_episodes:,} validation and test episodes).",
        "",
        "| Agent | One run, alone (min) | × SARSA | Core-hours, 30 runs | Wall time on 8 workers: 10 runs | 30 runs | 4 settings × 30 runs |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, minutes in rows:
        lines.append(
            f"| {name} | {minutes:.1f} | {minutes / sarsa_minutes:.0f}× | {30 * minutes / 60:.1f} | "
            f"{wall_hours(minutes, 10):.1f} h | {wall_hours(minutes, 30):.1f} h | {wall_hours(minutes, 120):.1f} h |"
        )
    par = speed["dqn_parallel"]
    solo = next(r for r in speed["dqn_solo"] if r["hidden"] == par["hidden"] and r["update_every"] == par["update_every"])
    mean_parallel = sum(par["steps_per_second_each"]) / len(par["steps_per_second_each"])
    lines += [
        "",
        f"Slowdown measured with {par['workers']} DQN processes at once: {solo['training']['steps_per_second']:,.0f} → "
        f"{mean_parallel:,.0f} steps/s each ({solo['training']['steps_per_second'] / mean_parallel:.2f}×). "
        f"Wall times above assume {SLOWDOWN_ON_8_WORKERS:.0f}× on 8 workers, as E1 saw.",
    ]
    text = "\n".join(lines) + "\n"
    (HERE / "results" / "projection.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
