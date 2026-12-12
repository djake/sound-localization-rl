"""Learning test analysis (HANDOFF.md, step 3): learning curves next to E1's featured SARSA setting,
and one table row per version.

    uv run python spikes/dqn_compute/analyze.py

Reads results/learning/<version>/run_NN.json and runs/E1_alpha0.01_epsilon0.1/run_*/summary.json.
Writes results/learning/learning_curves.{png,pdf} and results/learning/summary.md.

Definitions, applied to SARSA and DQN alike:
- best completion: each run's highest completion over its validation passes after training starts
  (the pass before training is left out: an untrained network declares now and then by luck); the
  actions relative to the oracle are from that same pass.
- final level: each run's mean completion over the passes from 360,000 episodes on (the last
  40,000 episodes of training).
- episodes to 95%: the first pass at which the run's completion reaches 95% of its final level.
  SARSA is validated every 5,000 episodes, DQN every 10,000; for a fair comparison only SARSA's
  passes at multiples of 10,000 count here.
Each table cell is the median across runs, with the range in brackets.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from learning_test import HANDOFF_VERSIONS, OUT as LEARNING, VERSIONS  # noqa: E402

from soundloc.analysis.style import (  # noqa: E402
    PANEL_HEIGHT, SECONDARY_INK, SERIES_COLORS, SERIES_LINESTYLES, SMALL_TEXT_SIZE, new_figure,
    save_figure, style_axes,
)

SARSA_SETTING = "E1_alpha0.01_epsilon0.1"
FINAL_FROM = 360_000
VERSION_LABELS = {
    "h64_every4": "DQN 2×64, every 4",
    "h64_every1": "DQN 2×64, every step",
    "h128_every4": "DQN 2×128, every 4",
    "h128_every1": "DQN 2×128, every step",
    "h64_every4_gamma0.99": "DQN 2×64, every 4, γ 0.99",
    "h64_every4_gamma0.8": "DQN 2×64, every 4, γ 0.8",
}


def load_dqn() -> dict[str, list[dict]]:
    runs = {}
    for version in VERSIONS:
        files = sorted((LEARNING / version).glob("run_[0-9][0-9].json"))
        runs[version] = [json.loads(f.read_text()) for f in files]
    return runs


def load_sarsa() -> list[dict]:
    """SARSA runs in the same shape as the DQN files' curves."""
    runs = []
    for f in sorted((REPO / "runs" / SARSA_SETTING).glob("run_*/summary.json")):
        summary = json.loads(f.read_text())
        curve = [{"episodes": int(k), **v} for k, v in summary["validation"].items()]
        curve.sort(key=lambda c: c["episodes"])
        runs.append({"curve": curve, "finished": True, "wall_time_s": summary["wall_time_s"]})
    return runs


def curves(runs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Episodes and one row per run, cut to the passes every run has reached."""
    n = min(len(r["curve"]) for r in runs)
    episodes = np.array([c["episodes"] for c in runs[0]["curve"][:n]])
    values = np.array([[c[key] for c in r["curve"][:n]] for r in runs])
    return episodes, values


def run_row(run: dict, *, every: int) -> dict:
    curve = run["curve"]
    best = max((c for c in curve if c["episodes"] > 0), key=lambda c: c["completion"])
    tail = [c["completion"] for c in curve if c["episodes"] >= FINAL_FROM]
    final = float(np.mean(tail)) if tail else float("nan")
    reached = None
    if final > 0:
        reached = next((c["episodes"] for c in curve if c["episodes"] % every == 0 and c["completion"] >= 0.95 * final), None)
    return {
        "best_completion": best["completion"],
        "actions_at_best": best["actions_relative_to_oracle"],
        "best_at": best["episodes"],
        "final_completion": final,
        "episodes_to_95": reached,
        "wall_min": run.get("wall_time_s", float("nan")) / 60,
    }


def cell(values: list, fmt: str) -> str:
    values = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not values:
        return "—"
    return f"{format(float(np.median(values)), fmt)} [{format(min(values), fmt)}–{format(max(values), fmt)}]"


def table(dqn: dict[str, list[dict]], sarsa: list[dict]) -> str:
    lines = [
        "| Agent | Runs | Best completion after training starts | Actions ÷ oracle at best | Final completion (360k–400k) | Episodes to 95% of final | Wall time per run (min) |",
        "|---|---|---|---|---|---|---|",
    ]
    rows = [(f"SARSA, E1 {SARSA_SETTING.removeprefix('E1_')}", sarsa, 10_000)]
    rows += [(VERSION_LABELS[v], dqn[v], 10_000) for v in VERSIONS if dqn[v]]
    for name, runs, every in rows:
        r = [run_row(run, every=every) for run in runs if run["finished"]]
        if not r:
            lines.append(f"| {name} | 0 finished | | | | | |")
            continue
        lines.append(
            f"| {name} | {len(r)} | {cell([x['best_completion'] for x in r], '.3f')} | {cell([x['actions_at_best'] for x in r], '.2f')} | "
            f"{cell([x['final_completion'] for x in r], '.3f')} | {cell([x['episodes_to_95'] for x in r], ',.0f')} | "
            f"{cell([x['wall_min'] for x in r], '.0f')} |"
        )
    return "\n".join(lines) + "\n"


def figure(dqn: dict[str, list[dict]], sarsa: list[dict]) -> None:
    fig, axes = new_figure(2, 1, height_per_row=PANEL_HEIGHT * 1.15)
    panels = [
        (axes[0][0], "completion", "Completion on validation", "Completion"),
        (axes[1][0], "actions_relative_to_oracle", "Actions relative to the oracle (a timeout counts as 50)", "Actions ÷ oracle"),
    ]
    # SARSA keeps its report colour (E1's first setting); DQN versions take the next slots.
    series = [("SARSA (E1 featured)", sarsa, SERIES_COLORS[0], SERIES_LINESTYLES[0])]
    series += [
        (VERSION_LABELS[v], dqn[v], SERIES_COLORS[i + 1], SERIES_LINESTYLES[(i + 1) % len(SERIES_LINESTYLES)])
        for i, v in enumerate(VERSIONS) if dqn[v]
    ]
    for ax, key, title, ylabel in panels:
        for label, runs, color, linestyle in series:
            episodes, values = curves(runs, key)
            ax.fill_between(episodes / 1000, values.min(axis=0), values.max(axis=0), color=color, alpha=0.15, linewidth=0)
            ax.plot(episodes / 1000, np.median(values, axis=0), color=color, linestyle=linestyle, linewidth=1.2,
                    label=f"{label} ({len(runs)} runs)")
        style_axes(ax, title=title, xlabel="Training episodes (thousands)", ylabel=ylabel)
        ax.set_xlim(0, 400)
    axes[0][0].set_ylim(0, 1)
    # The DQN versions' lines lie on top of each other when none of them learns, so say so in words.
    if dqn_never_completes({v: dqn[v] for v in HANDOFF_VERSIONS}):
        axes[0][0].text(390, 0.16, "4 DQN versions at γ 1: 0 after training starts", ha="right", va="bottom",
                        fontsize=SMALL_TEXT_SIZE, color=SECONDARY_INK)
        axes[1][0].text(390, 4.35, "4 DQN versions at γ 1: every episode times out", ha="right", va="top",
                        fontsize=SMALL_TEXT_SIZE, color=SECONDARY_INK)
    if dqn.get("h64_every4_gamma0.8"):
        axes[1][0].text(390, 0.3, "γ 0.8: declares on the first action, wherever it faces", ha="right", va="bottom",
                        fontsize=SMALL_TEXT_SIZE, color=SECONDARY_INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="outside lower center", ncol=2, fontsize=SMALL_TEXT_SIZE, frameon=False,
                        title="Line: median across runs. Band: range.", title_fontsize=SMALL_TEXT_SIZE)
    for text in [*legend.get_texts(), legend.get_title()]:
        text.set_color(SECONDARY_INK)
    save_figure(fig, LEARNING, "learning_curves")


def dqn_never_completes(dqn: dict[str, list[dict]]) -> bool:
    return all(c["completion"] == 0 for runs in dqn.values() for run in runs for c in run["curve"] if c["episodes"] > 0)


def main() -> None:
    dqn = load_dqn()
    sarsa = load_sarsa()
    figure(dqn, sarsa)
    text = table(dqn, sarsa)
    (LEARNING / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
