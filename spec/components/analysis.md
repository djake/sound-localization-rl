# Component: analysis and plots

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §2, §3.1 (E0, E1, E11), §4.8, and the component files [harness.md](harness.md) and [acoustic_table.md](acoustic_table.md).

## What this component is for

It turns finished experiments into the figures and tables for the report. Every figure answers one part of the research question (spec §2), and every number it shows can be traced to a file the harness wrote. It computes nothing that changes a result: it only reads summaries, evaluation files, and tables.

Anything marked **New** was first written down here and especially needs review.

## 1. Code layout and use

```
uv run python -m soundloc.analysis
```

It reads E1's and E11's runs from `runs/` and the committed room tables, and writes figures to `report/figures/` and tables to `report/tables/` (D61).

| Module | Holds |
|---|---|
| `soundloc/analysis/style.py` | One place for the figure style (below) |
| `soundloc/analysis/results.py` | Reading finished experiments, and writing each item's CSV |
| `soundloc/analysis/figures.py` | One function per figure in §2 |
| `soundloc/analysis/tables.py` | One function per table in §3 |
| `soundloc/analysis/deep_sarsa.py` | F15 and T8, deep Sarsa against the E1 setting shown alone |
| `soundloc/analysis/__main__.py` | Builds everything |

**Rules (New).**
- **Every figure and table writes its data next to it** as a CSV with the same name, so any number quoted in the report can be checked against a file.
- **Read-only.** The analysis reads experiment summaries, evaluation files, and tables, and writes only to `--out`. It never retrains or re-evaluates.
- **Deterministic.** The same inputs give byte-identical CSVs. Figures are saved as PDF (for LaTeX) and PNG (for review).
- **Uncertainty is always shown:** medians with interquartile ranges or min–max across runs, or 95% t-intervals, as [harness.md](harness.md) §6 defines.

**Style.** Set once in `style.py`, following Jake's assignment 3: one colour per E1 setting, used in every figure; hand-written rules in greys, with the best rule emphasized; a colour-blind-safe palette; axis labels with units; sizes set for the report's text width (4.75 in).

**Pooled test metrics.** Where a figure or table has "every test room together", it uses `test_all_rooms` from the run and experiment summaries (harness.md step 6), so every test episode counts once.

**Reads summaries only.** Every figure and table except F12 is built from the experiment and run summaries, which are committed, so the report's numbers can be rebuilt from the repository alone. F12 also reads the one test file its episodes come from, which is committed too.

**Without the hand-written rules (D61).** The rules are deferred until the team decides on them. Until then the oracle is the reference wherever the spec shows the best rule: F3 and F9 draw it as a line, and T1 has it as a row. F4 shows the setting alone. T2 is not built.

## 2. Figures

| ID | Figure | Data | Answers | Where |
|---|---|---|---|---|
| F1 | ITD and ILD against relative direction for the echo-free head table, with the raw KEMAR values overlaid. Not built: E0 is not in the report, and AT5 already checks the table against the KEMAR data (D61). | Echo-free table | E0: the head is simulated correctly | Appendix |
| F2 | ILD against relative direction at 50 ms, in each training room and each test room, averaged over every heading and stored reading, with the echo-free curve | Room tables | E0, and how the rooms differ | Appendix, or methods |
| F16 | ITD against relative direction, averaged over every heading, stored reading and training room, with a point at each of the 40 directions, a band of ±1 σ of the internal noise, the agent's five ITD bins at the current heading, and one front–back pair (27° and 153°) that falls in the same bin. Each room's curve is in the CSV (**New**). | Room tables, E1's bin edges, σ | What the agent hears; why one reading cannot tell front from back | Methods |
| F3 | Learning curves: median validation completion and actions relative to the oracle, with IQR, against training episodes, one line per E1 setting, with the best rule's test values as lines | E1 | Does it find the source; learning rate and ε | Main text |
| F4 | Completion by starting direction (all 40), the setting shown alone and the rules, with the starts within 18° of dead ahead and dead behind marked | E1 test files | Does it find the source; where it fails | Main text |
| F9 | Test completion and actions relative to the oracle in each test room, median and range across runs, every E1 setting and deep Sarsa | E1 and E11 | Room | Main text |
| F11 | Median test completion and actions relative to the oracle over the 2 × 2 grid of starting learning rate and ε | E1 | Learning rate and ε | Main text |
| F12 | Two or three example trajectories (heading and readings over time) for a start near dead behind | E1 test files, trajectory subset | How it behaves | Appendix |
| F15 | Against training episodes, the E1 setting shown alone and deep Sarsa: median validation completion with IQR, and the share of runs below 90% completion | E1 and E11 | Table or network: how well, and how dependably | Main text |

Retired (D57): F5–F8, F10, F13. The IDs are not reused. F14 and T7 are in draft PRs #31–#33.

**The setting shown alone.** F4 and F12 show one E1 setting, read from the harness's experiment summary ([harness.md](harness.md) §5), never chosen in the analysis.

F12's episodes are picked by a fixed rule, not by hand (**New**): run 0, the first test room, and the three lowest episode numbers, among those logged step by step, that start within 18° of directly behind. It shows the angle between nose and source, each action, and the ITD the agent was given.

## 3. Tables

| ID | Table | Answers |
|---|---|---|
| T1 | Every E1 setting and every rule: completion, declarations at the wrong heading, timeout rate, actions relative to the oracle, listens per episode, and return, as the median across runs with the range below it. Every test room together. The oracle is the last row. | Does it find the source; learning rate and ε |
| T2 | Each E1 setting against the best rule: the paired differences in completion and in actions relative to the oracle per run, median and 95% interval. Not built until the rules are (D61). | Does it find the source (D45, D58) |
| T5 | Failed runs, one row each: completion, and the timeout rate in the room where it is highest | §4.10 |
| T6 | Training and test rooms: size, materials, measured RT60, and ILD at 90° at 50 ms | Methods |
| T8 | The E1 setting shown alone and deep Sarsa: T1's columns, and the minutes one run took. `T8_deep_sarsa_paired.csv` holds the differences run by run, with 95% intervals. | Table or network |

Retired (D57): T3, T4. The IDs are not reused.

Tables are written as CSV and as LaTeX `tabular` fragments the report can `\input`, sized to fit the text width.

## Acceptance tests

### AT32. Every figure and table builds
- **Covers:** the whole component
- **Setup:** a small fake experiment in the harness's formats (2 settings and deep Sarsa, 3 runs, short evaluation files), plus a small test table.
- **Pass:** every figure and table in §2 and §3 is produced, each with its CSV, with no warnings. A second build gives byte-identical CSVs.

### AT33. The numbers match the harness
- **Covers:** `figures.py`, `tables.py`
- **Pass:** on the fake experiment, every value in the CSVs for F3, F9, F11, F15, T1, T2, and T8 equals the value computed directly from the experiment summaries or `stats.py` to 1e-9. The analysis writes nothing outside `--out`.

## Out of scope

- Computing results. That is the harness's job ([harness.md](harness.md)).
- The report's text and layout.
- Interactive dashboards.
