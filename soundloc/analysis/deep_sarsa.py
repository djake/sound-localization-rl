"""What the network changes (spec analysis.md §2 and §3, D75): the E1 setting shown alone, tabular
Sarsa, against deep Sarsa.

F15 shows how each learns, and how dependably. T8 shows how each scores on the test episodes, and how
long a run takes. Run i of each faces the same episodes, so T8's data also holds the differences
run by run.
"""
from pathlib import Path

import numpy as np

from soundloc.analysis import style
from soundloc.analysis.results import ExperimentResults, values_by_run, write_csv
from soundloc.analysis.tables import TEST_COLUMNS, oracle_cells, result_cells, write_tabular
from soundloc.harness.stats import across_runs

# F15's right panel counts the runs whose validation completion is below this.
LOW_COMPLETION = 0.9
# Tabular Sarsa as E1's first setting in the other figures, and deep Sarsa as in F9.
COLORS = (style.SERIES_COLORS[0], style.SERIES_COLORS[4])


def f15_deep_sarsa(tabular: ExperimentResults, deep: ExperimentResults, out_dir: Path) -> None:
    """Against training episodes: validation completion, as the median and interquartile range across
    runs (left), and the share of runs below 90% completion at that validation pass (right)."""
    figure, (axes,) = style.new_figure(1, 2, height_per_row=2.6)
    rows = []
    for result, label, color, linestyle in zip((tabular, deep), ("tabular Sarsa", "deep Sarsa"), COLORS, style.SERIES_LINESTYLES):
        episodes = [int(value) for value in result.summary["learning_curves"]["training_episodes"]["value"]]
        # One row per run, one column per validation pass.
        completion = np.array([
            [run["validation"][str(n_trained)]["completion"] for n_trained in episodes] for run in result.run_summaries
        ])
        median, q25, q75 = (np.quantile(completion, q, axis=0) for q in (0.5, 0.25, 0.75))
        share_low = np.mean(completion < LOW_COMPLETION, axis=0)

        thousands = np.array(episodes) / 1000
        axes[0].plot(thousands, median * 100, color=color, linestyle=linestyle, linewidth=1.1, label=label)
        axes[0].fill_between(thousands, q25 * 100, q75 * 100, color=color, alpha=0.15, linewidth=0)
        axes[1].plot(thousands, share_low * 100, color=color, linestyle=linestyle, linewidth=1.1)
        rows += [
            [result.experiment.name, n_trained, float(median[i]), float(q25[i]), float(q75[i]), float(completion[:, i].min()), float(share_low[i])]
            for i, n_trained in enumerate(episodes)
        ]

    axes[0].axhline(100, color=style.REFERENCE_COLOR, linestyle="--", linewidth=0.8, label="oracle")
    for ax, label in zip(axes, ("Completion (%)", f"Runs below {LOW_COMPLETION:.0%} completion (%)")):
        style.style_axes(ax, title="", xlabel="Training episodes (thousands)", ylabel=label)
        ax.set_ylim(0, 105)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=style.SMALL_TEXT_SIZE, frameon=False)
    style.save_figure(figure, out_dir, "F15_deep_sarsa")

    write_csv(out_dir / "F15_deep_sarsa.csv",
              ["experiment", "training_episodes", "completion_median", "completion_q25", "completion_q75", "completion_min",
               "share_of_runs_below_90"], rows)


def t8_deep_sarsa(tabular: ExperimentResults, deep: ExperimentResults, out_dir: Path) -> None:
    """Both agents on the test episodes of every test room together, as T1 does, with the minutes one
    run took. The second CSV holds deep Sarsa minus tabular Sarsa, run by run, with 95% intervals."""
    rows, tex_rows = [], []
    for name, result in (("Tabular Sarsa", tabular), ("Deep Sarsa", deep)):
        median_cells, range_cells, result_rows = result_cells(result)
        minutes = across_runs([run["wall_time_s"] / 60 for run in result.run_summaries])
        rows += [*result_rows, [result.experiment.name, "minutes_per_run", minutes["median"], minutes["min"], minutes["max"]]]
        tex_rows += [[name, *median_cells, f"{minutes['median']:.1f}"],
                     ["", *range_cells, f"{{\\footnotesize {minutes['min']:.1f}--{minutes['max']:.1f}}}"]]
    cells, oracle_rows = oracle_cells([tabular, deep])
    rows += oracle_rows
    tex_rows.append(["Oracle", *cells, ""])

    paired_rows = []
    for metric, _, _, _ in TEST_COLUMNS:
        differences = values_by_run(deep, metric) - values_by_run(tabular, metric)
        paired = across_runs(differences.tolist())
        paired_rows.append([metric, paired["median"], paired["mean"], paired["ci95_low"], paired["ci95_high"],
                            int(np.sum(differences > 0)), len(differences)])

    write_csv(out_dir / "T8_deep_sarsa.csv", ["experiment", "metric", "median", "min", "max"], rows)
    write_csv(out_dir / "T8_deep_sarsa_paired.csv",
              ["metric", "median_difference", "mean_difference", "ci95_low", "ci95_high", "n_runs_higher", "n_runs"], paired_rows)
    write_tabular(out_dir / "T8_deep_sarsa.tex", "l" + "r" * (len(TEST_COLUMNS) + 1),
                  ["Agent", *(heading for _, heading, _, _ in TEST_COLUMNS), "\\shortstack{Minutes\\\\/ run}"], tex_rows)
