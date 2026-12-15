"""What other bins change (spec analysis.md §2 and §3, D63): E1's setting with α₀ = 0.01, ε₀ = 0.1
against E6's settings, which differ from it only in the ITD and ILD bins at the current heading.

F14 shows how each learns, and T7 how each scores on the test episodes. Run i of each faces the
same episodes, so T7's data also holds the differences from E1 run by run.
"""
from pathlib import Path

import numpy as np

from soundloc.analysis import style
from soundloc.analysis.figures import HEADLINE_METRICS, SCALE
from soundloc.analysis.results import ExperimentResults, write_csv
from soundloc.analysis.tables import write_tabular
from soundloc.harness.stats import across_runs

# T7's columns: (metric, heading, scale for display, decimals).
T7_COLUMNS = (
    ("completion", "\\shortstack{Completion\\\\(\\%)}", 100.0, 1),
    ("wrong_heading", "\\shortstack{Wrong\\\\heading (\\%)}", 100.0, 1),
    ("timeout_rate", "\\shortstack{Timeouts\\\\(\\%)}", 100.0, 2),
    ("actions_relative_to_oracle", "\\shortstack{Actions /\\\\oracle}", 1.0, 2),
    ("listens_per_episode", "\\shortstack{Listens /\\\\episode}", 1.0, 1),
    ("mean_return", "Return", 1.0, 1),
)


def test_values(result: ExperimentResults, metric: str) -> np.ndarray:
    """One value per run, over every test room together."""
    runs = [run["test_all_rooms"] for run in result.run_summaries]
    if metric == "wrong_heading":
        # Every episode is completed, declared at the wrong heading, or timed out.
        return np.array([1 - run["completion"] - run["timeout_rate"] for run in runs])
    return np.array([run[metric] for run in runs])


def t7_finer_bins(results: dict[str, ExperimentResults], out_dir: Path) -> None:
    """Each agent on the test episodes: the median across runs, with the range below it. results
    maps each agent's bins, as shown, to its experiment, the one to compare with first."""
    baseline = next(iter(results.values()))
    rows, paired_rows, tex_rows = [], [], []
    for name, result in results.items():
        median_cells, range_cells = [name], [""]
        for metric, _, scale, decimals in T7_COLUMNS:
            values = test_values(result, metric)
            summary = across_runs(values.tolist())
            rows.append([result.experiment.name, metric, summary["median"], summary["min"], summary["max"]])
            median_cells.append(f"{summary['median'] * scale:.{decimals}f}")
            range_cells.append(f"{{\\footnotesize {summary['min'] * scale:.{decimals}f}--{summary['max'] * scale:.{decimals}f}}}")
            if result is not baseline:
                differences = values - test_values(baseline, metric)
                paired = across_runs(differences.tolist())
                paired_rows.append([result.experiment.name, metric, paired["median"], paired["mean"], paired["ci95_low"],
                                    paired["ci95_high"], int(np.sum(differences > 0)), len(differences)])
        tex_rows += [median_cells, range_cells]

    write_csv(out_dir / "T7_finer_bins.csv", ["experiment", "metric", "median", "min", "max"], rows)
    write_csv(out_dir / "T7_finer_bins_paired.csv",
              ["experiment", "metric", "median_difference", "mean_difference", "ci95_low", "ci95_high", "n_runs_higher", "n_runs"],
              paired_rows)
    write_tabular(out_dir / "T7_finer_bins.tex", "l" + "r" * len(T7_COLUMNS),
                  ["Bins", *(heading for _, heading, _, _ in T7_COLUMNS)], tex_rows)


def f14_finer_bins(results: dict[str, ExperimentResults], out_dir: Path) -> None:
    """Validation completion and actions relative to the oracle against training episodes: the
    median and interquartile range across runs, one line per agent."""
    figure, (axes,) = style.new_figure(1, 2, height_per_row=2.6)
    rows = []
    for series, (name, result) in enumerate(results.items()):
        curves = result.summary["learning_curves"]
        episodes = curves["training_episodes"]["value"]
        for ax, (metric, _) in zip(axes, HEADLINE_METRICS):
            median, q25, q75 = (np.array(curves[metric][key]) * SCALE[metric] for key in ("median", "q25", "q75"))
            color = style.SERIES_COLORS[series]
            thousands = np.array(episodes) / 1000
            ax.plot(thousands, median, color=color, linestyle=style.SERIES_LINESTYLES[series], linewidth=1.1, label=name)
            ax.fill_between(thousands, q25, q75, color=color, alpha=0.15, linewidth=0)
        rows += [[result.experiment.name, n_trained, *(
            curves[metric][key][i] for metric, _ in HEADLINE_METRICS for key in ("median", "q25", "q75")
        )] for i, n_trained in enumerate(episodes)]

    for ax, (metric, label) in zip(axes, HEADLINE_METRICS):
        ax.axhline(SCALE[metric], color=style.REFERENCE_COLOR, linestyle="--", linewidth=0.8, label="oracle")
        style.style_axes(ax, title="", xlabel="Training episodes (thousands)", ylabel=label)
    axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=style.SMALL_TEXT_SIZE, frameon=False)
    style.save_figure(figure, out_dir, "F14_finer_bins")

    write_csv(out_dir / "F14_finer_bins.csv",
              ["experiment", "training_episodes",
               *(f"{metric}_{key}" for metric, _ in HEADLINE_METRICS for key in ("median", "q25", "q75"))], rows)
