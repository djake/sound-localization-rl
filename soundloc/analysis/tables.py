"""One function per table (spec analysis.md §3). Each writes <name>.csv and <name>.tex, a LaTeX
tabular for the report to \\input.

T2 (each setting against the best hand-written rule) waits for the rules, which are deferred.
"""
from pathlib import Path

import numpy as np

from soundloc.agents.sarsa import SarsaSpec
from soundloc.analysis.results import ExperimentResults, room_label, values_by_run, write_csv
from soundloc.harness.experiment import Experiment
from soundloc.grid import N_DIRECTIONS
from soundloc.harness.stats import across_runs
from soundloc.table import load_named_table

# T1's and T8's columns: (metric, heading, scale for display, decimals). Headings are stacked on two
# lines to keep the table within the page.
TEST_COLUMNS = (
    ("completion", "\\shortstack{Completion\\\\(\\%)}", 100.0, 1),
    ("wrong_heading", "\\shortstack{Wrong\\\\heading (\\%)}", 100.0, 1),
    ("timeout_rate", "\\shortstack{Timeouts\\\\(\\%)}", 100.0, 1),
    ("actions_relative_to_oracle", "\\shortstack{Actions /\\\\oracle}", 1.0, 2),
    ("listens_per_episode", "\\shortstack{Listens /\\\\episode}", 1.0, 1),
    ("mean_return", "Return", 1.0, 1),
)
# The columns naming a setting.
SETTING_HEADER = ["$\\alpha_0$", "$\\varepsilon_0$"]
# 90° to the left, as a direction relative to the nose.
LEFT_90_IDX = N_DIRECTIONS // 4


def result_cells(result: ExperimentResults) -> tuple[list[str], list[str], list[list[object]]]:
    """An experiment's test results in TEST_COLUMNS, over every test room together: the cells for the
    median across runs, the cells for its range, and the rows of the CSV."""
    median_cells, range_cells, rows = [], [], []
    for metric, _, scale, decimals in TEST_COLUMNS:
        summary = across_runs(values_by_run(result, metric).tolist())
        rows.append([result.experiment.name, metric, summary["median"], summary["min"], summary["max"]])
        median_cells.append(f"{summary['median'] * scale:.{decimals}f}")
        range_cells.append(f"{{\\footnotesize {summary['min'] * scale:.{decimals}f}--{summary['max'] * scale:.{decimals}f}}}")
    return median_cells, range_cells, rows


def oracle_cells(results: list[ExperimentResults]) -> tuple[list[str], list[list[object]]]:
    """The oracle on the same test episodes. It turns straight to the source and declares, so it
    always completes, never times out and never listens."""
    # Every run is tested on the same episodes, so the oracle's return is the same in every run.
    returns = {float(value) for result in results for value in values_by_run(result, "oracle_mean_return")}
    if len(returns) != 1:
        raise ValueError("the runs were not tested on the same episodes")
    oracle = {"completion": 1.0, "wrong_heading": 0.0, "timeout_rate": 0.0, "actions_relative_to_oracle": 1.0,
              "listens_per_episode": 0.0, "mean_return": returns.pop()}
    cells = [f"{oracle[metric] * scale:.{decimals}f}" for metric, _, scale, decimals in TEST_COLUMNS]
    return cells, [["oracle", metric, value, value, value] for metric, value in oracle.items()]


def t1_settings(results: list[ExperimentResults], out_dir: Path) -> None:
    """Every setting on the test episodes of every test room together: the median across runs,
    with the range (minimum to maximum) in small type below it. The oracle, on the same episodes,
    is the last row."""
    rows, tex_rows = [], []
    for result in results:
        median_cells, range_cells, result_rows = result_cells(result)
        rows += result_rows
        tex_rows += [[*_setting_cells(result.experiment), *median_cells], ["", "", *range_cells]]
    cells, oracle_rows = oracle_cells(results)
    rows += oracle_rows
    tex_rows.append(["\\multicolumn{2}{l}{Oracle}", *cells])

    write_csv(out_dir / "T1_settings.csv", ["experiment", "metric", "median", "min", "max"], rows)
    write_tabular(out_dir / "T1_settings.tex", "ll" + "r" * len(TEST_COLUMNS),
                  [*SETTING_HEADER, *(heading for _, heading, _, _ in TEST_COLUMNS)], tex_rows)


def t5_failed_runs(results: list[ExperimentResults], out_dir: Path) -> None:
    """Every run whose test timeout rate is above 5% in some room, as the experiment summaries list
    them: its completion over every test room together, and the room where it times out most."""
    rows, tex_rows = [], []
    for result in results:
        for run_idx in result.summary["failed_runs"]:
            run = result.run_summaries[run_idx]
            timeout_rates = {room: run["test"][room]["timeout_rate"] for room in result.experiment.sound_environment.test_rooms}
            worst_room = max(timeout_rates, key=timeout_rates.__getitem__)
            completion = run["test_all_rooms"]["completion"]
            rows.append([result.experiment.name, run_idx, completion, worst_room, timeout_rates[worst_room]])
            tex_rows.append([*_setting_cells(result.experiment), str(run_idx), f"{completion * 100:.1f}", room_label(worst_room),
                             f"{timeout_rates[worst_room] * 100:.1f}"])

    write_csv(out_dir / "T5_failed_runs.csv", ["experiment", "run", "completion", "worst_room", "timeout_rate"], rows)
    if not tex_rows:
        tex_rows = [["\\multicolumn{6}{l}{None}"]]
    write_tabular(out_dir / "T5_failed_runs.tex", "llrrlr",
                  [*SETTING_HEADER, "Run", "Completion (\\%)", "Worst room", "Timeouts there (\\%)"], tex_rows)


def t6_rooms(*, training_rooms: tuple[str, ...], test_rooms: tuple[str, ...], out_dir: Path) -> None:
    """Each room: what it is used for, its size, its surfaces, its measured RT60, and its mean ILD for
    a source 90° to the left, from the room's table."""
    rows, tex_rows = [], []
    for use, table_id in [*(("training", room) for room in training_rooms), *(("test", room) for room in test_rooms)]:
        table = load_named_table(table_id)
        materials = table.meta["config"]["room"]["materials"]
        size_m = [f"{length:g}" for length in table.meta["config"]["room"]["size_m"]]
        ild_left_90_db = float(np.mean([
            table.ild_db[heading, (heading + LEFT_90_IDX) % N_DIRECTIONS, :] for heading in range(N_DIRECTIONS)
        ]))
        rt60_s = float(table.meta["rt60_measured_s"])
        rows.append([table_id, use, " × ".join(size_m), rt60_s, ild_left_90_db, *(materials[surface] for surface in sorted(materials))])
        surfaces = "; ".join(f"{surface}: {materials[surface].replace('_', ' ')}" for surface in sorted(materials))
        size = "$" + " \\times ".join(size_m) + "$"
        tex_rows.append([room_label(table_id), size, f"{rt60_s:.2f}", f"{ild_left_90_db:.1f}", surfaces])

    surfaces_header = sorted(load_named_table(training_rooms[0]).meta["config"]["room"]["materials"])
    write_csv(out_dir / "T6_rooms.csv", ["room", "use", "size_m", "rt60_measured_s", "ild_left_90_db", *surfaces_header], rows)
    write_tabular(out_dir / "T6_rooms.tex", "llrrp{5.4cm}",
                  ["Room", "Size (m)", "RT60 (s)", "\\shortstack{ILD at $90^\\circ$\\\\left (dB)}", "Surfaces"], tex_rows)


def _setting_cells(experiment: Experiment) -> list[str]:
    """The starting learning rate and ε, as a table's first two cells."""
    agent = experiment.agent
    if not isinstance(agent, SarsaSpec):
        raise ValueError(f"no table columns for {type(agent).__name__}")
    return [f"{agent.settings.alpha_start:g}", f"{agent.settings.epsilon_start:g}"]


def write_tabular(path: Path, column_spec: str, header: list[str], rows: list[list[str]]) -> None:
    lines = [
        f"\\begin{{tabular}}{{{column_spec}}}",
        "\\hline",
        " & ".join(header) + " \\\\",
        "\\hline",
        *(" & ".join(row) + " \\\\" for row in rows),
        "\\hline",
        "\\end{tabular}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
