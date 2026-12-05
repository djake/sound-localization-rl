# Tasks and build order

*Status: Draft. Step 5 of the plan in [README.md](README.md).*

This turns the spec and the seven component files into ordered tasks. Coding agents write all of it, the learning algorithms included (D43). The order builds a **thin slice first**: a fast end-to-end pipeline on the formula front end. Then real acoustics, then the full harness, then the experiments.

**Target (D49):** working code and every figure within one day of starting the build, so 14–16 hours of wall time with buffer (estimate). Three things make that possible: agents review and merge most of their own work, three agents work in parallel, and the evaluation output is small enough for the laptop's disk.

Task IDs (W1…) are local to this file and are not reused.

## Ground rules for every task

- **Inputs:** the coding agent is given `spec.md`, the task's component file, and the acceptance tests it must pass. It builds only from **Frozen** sections. If it hits something the spec doesn't answer, it stops and raises an open question; it does not guess.
- **One task, one pull request,** on its own branch (a git worktree per agent). Tests are named after their acceptance test (`test_at15_...`).
- **Fast and slow tests (New).** Tests that build tables or train for minutes are marked `@pytest.mark.slow`: AT1, AT4, AT5, AT6, AT12, and AT26. CI runs the fast tests on every PR. The agent runs the slow tests on the laptop and pastes their output into the PR.
- The spikes' scaffolding (`spikes/ild_window/scaffold/`, `spikes/head_ild_pilot/common.py`) is a tested reference, not code to copy unchanged.

## Review policy (D49)

Every PR is reviewed before it merges, but most reviews are done by an agent, not a person.

- **Agent review, for every PR.** A second agent that did not write the code reviews it against the component file and the acceptance tests. It reports findings ranked by severity. The author fixes every serious finding, or the PR does not merge.
- **Merge gate:** CI's fast tests pass, the slow tests' output is pasted into the PR when they apply, and the reviewer agent has no open serious findings.

| Tier | Who merges | Human role | Tasks |
|---|---|---|---|
| **1. Agent-merged** | The author agent, after the gate | None required. Anyone may read it later. | W0e, W1, W2, W4, W5, W6, W9, W11, W12, W13, W15 |
| **2. Agent-merged, human read the same day** | The author agent, after the gate | A team member reads it within the day, without blocking the build. A problem means a revert or a fix PR. | W3 (cue function and estimators), W7 (Q-learning and SARSA), W10 (head receiver), W14 (statistics and the room-effect test). These carry the science. |
| **Checkpoints** | A team member, about 15 minutes each | These block. | **C1** after milestone M2: does the rebuilt pipeline reproduce the spikes? Only then spend compute on E4 and E2. **C2** at the end: do the figures make sense? |

Spec changes still go through the normal review (README, "How to make a change").

## Phase 0: before build day

| Task | What | Who | Blocks |
|---|---|---|---|
| W0a | Review #20 and the component files. Move sections to Agreed, then Frozen, ideally in one sitting. | Team | Everything |
| W0b | ~~Settle OQ22 and choose HO4~~ Done 2026-12-05 (D41, D42) | — | — |
| W0c | ~~Settle OQ17~~ Done 2026-12-05 (D45) | — | — |
| W0d | ~~Decide what happens to `sim/`~~ Deleted 2026-12-05 (D46) | — | — |
| W0e | Repository setup: `pyproject.toml` to Python 3.11 with the `soundloc` package, pin numpy and pyroomacoustics 0.10.1, add the fast pytest run to CI with the `slow` marker, ignore `runs/` and `.cache/` | Agent | W1 |

**Sections each phase needs Frozen.** Phase 1: §4.1, §4.4–§4.7, §4.9, §5. Phase 2: §4.2, §4.3, §4.12. Phases 3–5: §2, §3.1, §4.8, §4.10.

**The day before (checklist).**
- [ ] #20 is merged and the sections above are Frozen.
- [ ] One team member is on call for the same-day reads and checkpoints C1 and C2.
- [ ] The laptop has at least 20 GB free and no other heavy work planned. The spikes ran slower on a busy machine.
- [ ] The KEMAR file is already downloaded (it is in `.cache/` from the spikes), so the build doesn't depend on the network.

## Phase 1: thin slice on the formula front end

| Task | What | Component file | Tests | Depends on | Tier |
|---|---|---|---|---|---|
| W1 | Package skeleton and config loader | [interfaces.md](components/interfaces.md) §1–§2 | AT14 | W0e | 1 |
| W2 | Grid helpers and random streams | [grid_and_seeding.md](components/grid_and_seeding.md) | AT2, AT7, AT8, AT9, AT19 | W1 | 1 |
| W3 | Cue function: onset, ITD, ILD | [acoustic_table.md](components/acoustic_table.md) §1 | AT10, AT11, AT21 | W1 | 2 |
| W4 | Environment with the formula front end | [environment.md](components/environment.md) | AT3 (items 2–4), AT15, AT16 (items 1–4), AT17, AT18 | W2 | 1 |
| W5 | Agent interface, state builders, schedules, baselines, random agent, policy files | [agents.md](components/agents.md) §1–§4, §6, §7 | AT22, AT23, AT25 | W4 | 1 |
| W6 | Harness: one episode, one run, metrics | [harness.md](components/harness.md) §1–§4 | AT27 (item 1), AT28, AT29 | W5 | 1 |
| W7 | Tabular Q-learning and SARSA | [agents.md](components/agents.md) §5 | AT24, AT26 | W5 | 2 |
| W8 | One learning-curve figure (F3) from a short run | [analysis.md](components/analysis.md) | (none; a visual check) | W6, W7, W15 | 1 |

**Milestone M1:** the whole pipeline runs end to end on the formula front end, and AT3 passes with two agents.

## Phase 2: real acoustics

| Task | What | Component file | Tests | Depends on | Tier |
|---|---|---|---|---|---|
| W9 | Table builder and loader, point-mic receiver | [acoustic_table.md](components/acoustic_table.md) §2–§3 | AT1, AT4 (point mics), AT12, AT13 | W3 | 1 |
| W10 | Head receiver, named materials, the 100 ms shortcut, source clearance | [acoustic_table.md](components/acoustic_table.md) §2 | AT4, AT5, AT6 on a test room | W9 | 2 |
| W11 | Build the nine tables: echo-free, T1–T4, HO1–HO4. Record their SHA-256. | [acoustic_table.md](components/acoustic_table.md) | AT6 for every room | W10 | 1 |
| W12 | Derive the ILD edge and noise ratio from the training tables, and write them into the base run config | spec.md §4.4 | AT20 | W11 | 1 |
| W13 | Table front end in the environment, with multiple rooms | [environment.md](components/environment.md) | AT16 (item 5), AT19, AT3 in full | W11, W4 | 1 |

**Milestone M2:** the thin slice runs on the real tables and reproduces the spikes within noise. Targets: the check rule near 988 at σ 20 µs, and the B + ILD learners near the ILD window spike's 50 ms numbers at σ 80 µs (SARSA about 967–973 across rooms). Then checkpoint **C1**.

## Phase 3: the full harness

| Task | What | Component file | Tests | Depends on | Tier |
|---|---|---|---|---|---|
| W14 | Experiment runner, resuming, seed statistics, the room-effect test, the featured-agent rule | [harness.md](components/harness.md) §5–§6 | AT27 (items 2–3), AT30, AT31 | W6 | 2 |
| W15 | All figures and tables, built first against a fake experiment in the harness's formats and checked against real output at W20 | [analysis.md](components/analysis.md) | AT32, AT33 | W1 | 1 |

## Phase 4: retired

W16 and W17 (the team writing its own learners, then swapping out throwaway ones) were removed when agents took on the algorithms (D43). The IDs are not reused.

## Phase 5: experiments

| Task | What | Compute (estimate) | Depends on |
|---|---|---|---|
| W18 | Run E4 (validation only, no test passes) and write the chosen settings into the base run config | 30–60 min on 5 workers | W12, W13, W14, W7, C1 |
| W19 | Run E1–E3 (the E2 sweep) and the baselines | 1–1.5 h on 5 workers | W18 |
| W20 | Build the figures and tables, run the room-effect test, then checkpoint **C2** | Minutes | W15, W19 |

## Build day: three tracks

Three agents work in parallel, each in its own worktree. The modules barely overlap, so merge conflicts should be rare. Hours are from the start of the build (estimates).

| Hours | Track A: environment and agents | Track B: acoustics | Track C: harness and analysis |
|---|---|---|---|
| 0–1 | W0e, W1 (one agent; the others wait) | | |
| 1–4 | W2, W4 | W3, W9 | W15 against fake data |
| 4–7 | W5, then W7 | W10, then W11 (table builds, about 45 min) | W6 once W5 lands, then W14 |
| 7–9 | M1 | W12 | W13, then M2 and checkpoint C1 |
| 9–10.5 | | | W18: E4 |
| 10.5–12 | | | W19: E2 and baselines |
| 12–13 | | | W20 and checkpoint C2 |

**What could slip.** A failed check at C1 means debugging before any experiments run, which is the main risk to the day. A slow table build delays M2 but not the other tracks. **Fallback:** the spikes already built head tables for all nine rooms (in `.cache/head_ild_pilot/` and `.cache/oq22_ho4/`). An adapter could feed them to the environment for plots while the builder is fixed.
