# Component: analysis and plots

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §2 (H1–H5), §3.1 (E0–E4), §4.8, and the component files [harness.md](harness.md) and [acoustic_table.md](acoustic_table.md).

## What this component is for

It turns finished experiments into the figures and tables for the report. Every figure answers one hypothesis or experiment, and every number it shows can be traced to a file the harness wrote. It computes nothing that changes a result: it only reads summaries, evaluation files, and tables.

Anything marked **New** was first written down here and especially needs review.

## 1. Code layout and use

```
python -m soundloc.analysis --experiments experiments/E2_noise_sweep experiments/E4_grid \
    --tables .cache/tables --out report/figures
```

| Module | Holds |
|---|---|
| `soundloc/analysis/style.py` | One place for the figure style (below) |
| `soundloc/analysis/figures.py` | One function per figure in §2 |
| `soundloc/analysis/tables.py` | One function per table in §3 |
| `soundloc/analysis/__main__.py` | Builds everything, or one item with `--only F6` |

**Rules (New).**
- **Every figure and table writes its data next to it** as a CSV with the same name, so any number quoted in the report can be checked against a file.
- **Read-only.** The analysis reads experiment summaries, evaluation files, and tables, and writes only to `--out`. It never retrains or re-evaluates.
- **Deterministic.** The same inputs give byte-identical CSVs. Figures are saved as PDF (for LaTeX) and PNG (for review).
- **Uncertainty is always shown:** medians with interquartile ranges or min–max across seeds, or 95% t-intervals, as [harness.md](harness.md) §6 defines.

**Style.** Set once in `style.py`: one colour per algorithm, used in every figure (Q-learning and SARSA); hand-written rules in greys, with the best rule at each noise level emphasized; a colour-blind-safe palette; axis labels with units; sizes set for the report's column width. The noise axis is logarithmic.

## 2. Figures

| ID | Figure | Data | Answers | Where |
|---|---|---|---|---|
| F1 | ITD and ILD against relative direction for the echo-free head table, with the raw KEMAR values overlaid | Echo-free table | E0: the head is simulated correctly | Appendix |
| F2 | ILD against relative direction in each room at 50 ms, with the echo-free curve | Room tables | E0 and the setup for H5: echoier rooms wash ILD out | Appendix, or methods |
| F3 | Learning curves at base noise: median validation return and IQR against training episodes, both algorithms, with the best rule's test return as a line | E2 at σ 20 | H1 | Main text |
| F4 | Completion by starting direction (all 40), agents and rules at base noise, with the starts within 18° of dead ahead and dead behind marked | E2 at σ 20 test files | H2 | Main text |
| F5 | Share of declared episodes that turned before declaring: starts within 18° of ahead, within 18° of behind, and the rest, for each noise level and each room | E2 test files | H2 | Main text |
| F6 | Return (and fraction of oracle) against noise level, both algorithms and every rule | E2 | H3 | Main text |
| F7 | Listens per episode against noise level, agents and rules | E2 | H3 | Main text |
| F8 | Action mix against noise level: shares of turns, listens, and declares | E2 test files | Strategy analysis | Main text or appendix |
| F9 | Test return in each training and held-out room at each noise level, median and range across seeds | E2 test files | H4 | Main text |
| F10 | Room effect at σ 80 µs: test return per room against measured RT60, both algorithms, with the paired echo-free − T4 gap and its interval | E2 test files, `stats.py` | H5 | Main text |
| F11 | E4 heatmaps: median validation return over the 4 × 4 grid of starting learning rate and ε, one panel per algorithm, the chosen cell marked | E4 | Algorithm comparison (D44) | Comparison section |
| F12 | Two or three example trajectories (heading and readings over time) for a start near dead behind, at low and high noise | E2 test files, trajectory subset | H2, strategy analysis | Appendix |
| F13 | Q-learning against SARSA: learning curves at base noise, and test return across noise levels, with the best rule for reference | E2 | Algorithm comparison (D44) | Comparison section |

**The featured agent (D44).** F3–F10, F12, and T1–T4 show the featured agent only, alongside the rules. The other algorithm appears in F11, F13, and the appendix versions of those tables. Which agent is featured is read from the harness's experiment summary ([harness.md](harness.md) §5), never chosen in the analysis.

F12's episodes are picked by a fixed rule, the lowest episode numbers that match each case, not by hand (**New**).

## 3. Tables

| ID | Table | Answers |
|---|---|---|
| T1 | For each noise level, every agent and rule: test return, fraction of oracle, completion, timeout rate, listens per episode. Training rooms pooled. | H1, H3 headline |
| T2 | Agents against the best rule at each noise level: the paired difference in return per seed, median and 95% interval | H1 (D45) |
| T3 | The room-effect test: per algorithm, number of seeds, mean gap, interval, pass or fail, and the rank correlation with RT60 | H5 |
| T4 | Held-out against training rooms: the drop in return per room and noise level | H4 |
| T5 | Failed seeds: run, timeout rate, and room | §4.10 |
| T6 | Rooms: materials, measured RT60, and ILD at 90° at 50 ms | Methods |

Tables are written as CSV and as LaTeX `tabular` fragments the report can `\input`.

## Acceptance tests

### AT32. Every figure and table builds
- **Covers:** the whole component
- **Setup:** a small fake experiment in the harness's formats (2 algorithms, 2 noise levels, 3 seeds, short evaluation files), plus a small test table.
- **Pass:** every figure F1–F13 and table T1–T6 is produced, each with its CSV, with no warnings. A second build gives byte-identical CSVs.

### AT33. The numbers match the harness
- **Covers:** `figures.py`, `tables.py`
- **Pass:** on the fake experiment, every value in the CSVs for F3, F6, F10, T1, and T3 equals the value computed directly from the experiment summaries or `stats.py` to 1e-9. The analysis writes nothing outside `--out`.

## Out of scope

- Computing results. That is the harness's job ([harness.md](harness.md)).
- The report's text and layout.
- Interactive dashboards.
