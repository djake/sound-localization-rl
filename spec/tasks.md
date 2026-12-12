# Tasks and build order

*Status: Build done 2026-12-06 (#23). Kept as a record of the plan; where the build differs, D61 says how.*

## Where the build stands (2026-12-08)

| | Tasks |
|---|---|
| **Done** | W1, W2, W4–W8, W12–W15, W18, W20, W21 |
| **Done differently** | W1: the config loader was dropped, and AT14 with it; experiments are Python modules (D61) |
| **Waiting on the rules decision** (D61) | W5's baselines and random agent (AT23), W7's learning check (AT26, which needs the check rule), W18's baseline runs, and T2 |
| **Not done** | W0a: sections were never moved to Agreed or Frozen; the team reviewed by PR (#20–#24) instead. Checkpoints C1 and C2 were not held as formal steps, though #23's results match the spikes, which is what C1 checks. |
| **Gap** | AT20 is not written. The ILD edge (1.0 dB) is set in `soundloc/experiments/e1.py`, not derived from the training tables and checked. It matches the spikes' derivation, so a test is missing, not a value. |

This turns the spec and the seven component files into ordered tasks. Coding agents write all of it, the learning algorithms included (D43). The order builds a **thin slice first**: a fast end-to-end pipeline on the formula front end. Then the real tables, the full harness, and the experiments.

**Target (D49):** working code and every figure within one day of starting the build. The estimate is about 8 hours of wall time, 10–11 with buffer. Four things make that possible:
- agents review and merge most of their own work;
- two agents work in parallel;
- the tables come ready-made from the spikes and are committed (D50, D55);
- the evaluation output is small enough for the laptop's disk.

Task IDs (W1…) are local to this file and are not reused.

## Ground rules for every task

- **Inputs:** the coding agent is given `spec.md`, the task's component file, and the acceptance tests it must pass. It builds only from **Frozen** sections. If it hits something the spec doesn't answer, it stops and raises an open question; it does not guess.
- **One task, one pull request,** on its own branch (a git worktree per agent). Tests are named after their acceptance test (`test_at15_...`).
- **Fast and slow tests.** Tests that train for minutes or need the KEMAR data are marked `@pytest.mark.slow`: AT5 and AT26. (AT4 and AT6 only read the committed tables and take under a second, so they are fast.) `uv run pytest` skips slow tests; `uv run pytest -m slow` runs only them. CI runs the fast tests on every PR. The agent runs the slow tests on the laptop and pastes their output into the PR.
- The spikes' scaffolding (`spikes/ild_window/scaffold/`) is a tested reference, not code to copy unchanged.

## Review policy (D49)

Every PR is reviewed before it merges, but most reviews are done by an agent, not a person.

- **Agent review, for every PR.** A second agent that did not write the code reviews it against the component file and the acceptance tests. It reports findings ranked by severity. The author fixes every serious finding, or the PR does not merge.
- **Merge gate:** CI's fast tests pass, the slow tests' output is pasted into the PR when they apply, and the reviewer agent has no open serious findings.

| Tier | Who merges | Human role | Tasks |
|---|---|---|---|
| **1. Agent-merged** | The author agent, after the gate | None required. Anyone may read it later. | W0e, W1, W2, W4, W5, W6, W8, W12, W13, W15 |
| **2. Agent-merged, human read the same day** | The author agent, after the gate | A team member reads it within the day, without blocking the build. A problem means a revert or a fix PR. | W7 (SARSA), W14 (statistics and the setting choice), W21 (the tables' checks). These carry the science. |
| **Checkpoints** | A team member, about 15 minutes each | These block. | **C1** after milestone M2: does the pipeline on the real tables reproduce the spikes? Only then spend compute on E1. **C2** at the end: do the figures make sense? |

Spec changes still go through the normal review (README, "How to make a change").

## How to launch a task

Anyone on the team can run build day. Start one coding agent per track, each in its own git worktree, and give it the task's brief. When its PR is up, start a separate reviewer agent on that PR. Fill in the bracketed parts from the task tables below.

**Author brief (template).**

```
You are building task [W#: name] for the sound-localization RL project.
Read spec/spec.md, spec/components/[component file], and spec/tasks.md (ground rules
and review policy). Build only what the task's row asks for, from Frozen sections. If the
spec doesn't answer something, stop and say so; don't guess.
Write the code under soundloc/ (or tools/), with tests named after their acceptance tests
([AT list]), so each test name contains its ID. Mark tests that train for minutes or need the
KEMAR data with @pytest.mark.slow and run them yourself.
Open a pull request on branch task/[w#]-[short-name]. In its description: what you built,
the acceptance tests and their results (paste slow-test output), and anything you were
unsure of. Do not merge until a reviewer agent has reviewed it (below).
```

**Reviewer brief (template).**

```
Review pull request #[n] (task [W#]) for the sound-localization RL project. You did not
write it. Check it against spec/spec.md and spec/components/[component file]: does it
do what the spec says, do its tests really check the acceptance tests [AT list], and
could anything give wrong results silently? Run the fast tests. Report findings ranked
by severity (serious / minor), each with the file, the line, and why it matters.
Do not fix the code yourself.
```

The author fixes every serious finding, then merges once the gate in "Review policy" is met. Tier 2 tasks also get a human read the same day.

## Phase 0: before build day

| Task | What | Who | Blocks |
|---|---|---|---|
| W0a | Review #20 and the component files. Move sections to Agreed, then Frozen, ideally in one sitting. | Team | Everything |
| W0b | ~~Settle OQ22 and choose HO4~~ Done 2026-12-05 (D41, D42) | — | — |
| W0c | ~~Settle OQ17~~ Done 2026-12-05 (D45) | — | — |
| W0d | ~~Decide what happens to `sim/`~~ Deleted 2026-12-05 (D46) | — | — |
| W0e | Repository setup: ~~Python 3.12, the `soundloc` package, uv with a lockfile, the fast pytest run in CI (`.github/workflows/tests.yml`), ignore `runs/` and `.cache/`~~ done 2026-12-06 | Agent | W1 |

**Sections each phase needs Frozen.** Phase 1: §4.1, §4.4–§4.7, §4.9, §5. Phase 2: §4.2, §4.3, §4.12. Phases 3 and 5: §2, §3.1, §4.8, §4.10.

**The day before (checklist).**
- [ ] #20 is merged and the sections above are Frozen.
- [ ] One team member is on call for the same-day reads and checkpoints C1 and C2.
- [ ] The machine running W21 can download the KEMAR file (about 125 MB) for AT5, or already has it.
- [ ] The laptop has at least 15 GB free and no other heavy work planned.

## Phase 1: thin slice on the formula front end

| Task | What | Component file | Tests | Depends on | Tier |
|---|---|---|---|---|---|
| W1 | Package skeleton and config loader | [interfaces.md](components/interfaces.md) §1–§2 | AT14 | W0e | 1 |
| W2 | Grid helpers and random streams | [grid_and_seeding.md](components/grid_and_seeding.md) | AT2, AT7, AT8, AT9, AT19 | W1 | 1 |
| W4 | Environment with the formula front end | [environment.md](components/environment.md) | AT3 (items 2–4), AT15, AT16 (items 1–4), AT17, AT18 | W2 | 1 |
| W5 | Agent interface, state builder, schedules, baselines, random agent, policy files | [learning_agents.md](components/learning_agents.md) §1–§4, §6, §7 | AT22, AT23, AT25 | W4 | 1 |
| W6 | Harness: one episode, one run, metrics | [harness.md](components/harness.md) §1–§4 | AT27 (item 1), AT28, AT29 | W5 | 1 |
| W7 | Tabular SARSA | [learning_agents.md](components/learning_agents.md) §5 | AT24, AT26 | W5 | 2 |
| W22 | Tabular Q-learning (D62) | [learning_agents.md](components/learning_agents.md) §5 | AT24, AT25 | W7 | 2 |
| W8 | One learning-curve figure (F3) from a short run | [analysis.md](components/analysis.md) | (none; a visual check) | W6, W7, W15 | 1 |

**Milestone M1:** the whole pipeline runs end to end on the formula front end, and AT3 passes with two agents.

## Phase 2: the real tables

| Task | What | Component file | Tests | Depends on | Tier |
|---|---|---|---|---|---|
| W21 | Load the nine committed tables (`spikes/shared_tables/tables/`) and verify them | [acoustic_table.md](components/acoustic_table.md) | AT4, AT5, AT6, AT13 | W1 | 2 |
| W12 | Derive the ILD edge and noise ratio from the training tables, and write them into the base run config | spec.md §4.4 | AT20 | W21 | 1 |
| W13 | Table front end in the environment, with multiple rooms | [environment.md](components/environment.md) | AT16 (item 5), AT19, AT3 in full | W21, W4 | 1 |

Retired with the table builder (D50): W3 (cue function), W9 (point-mic builder), W10 (head receiver), W11 (building tables). The IDs are not reused.

**Milestone M2:** the thin slice runs on the real tables and reproduces the spikes within noise. Targets: the check rule near 988 at σ 20 µs, and SARSA with state B + ILD near the ILD window spike's 50 ms numbers at σ 80 µs (about 967–973 across rooms). The experiments also use σ 80 µs (D60). Then checkpoint **C1**.

## Phase 3: the full harness

| Task | What | Component file | Tests | Depends on | Tier |
|---|---|---|---|---|---|
| W14 | Experiment runner, resuming, seed statistics, the choice of the setting shown alone | [harness.md](components/harness.md) §5–§6 | AT27 (items 2–3), AT30 | W6 | 2 |
| W15 | ~~All figures and tables, built first against a fake experiment in the harness's formats~~ done 2026-12-06, without the rules (D61); checked against real output at W20 | [analysis.md](components/analysis.md) | AT32, AT33 | W1 | 1 |

## Phase 4: retired

W16 and W17 (the team writing its own learners, then swapping out throwaway ones) were removed when agents took on the algorithms (D43). The IDs are not reused.

## Phase 5: experiments

| Task | What | Compute (estimate) | Depends on |
|---|---|---|---|
| W18 | Run E1 (SARSA, 4 settings × 30 seeds) and the baselines | 15–25 min on 8 workers | W12, W13, W14, W7, C1 |
| W20 | Build the figures and tables, then checkpoint **C2** | Minutes | W15, W18 |
| W23 | Run E5 (Q-learning, 4 settings × 30 runs) (D62) | Minutes on 12 workers | W22, W18 |

W19 (the old E1–E3 run) was folded into W18 (D57). The ID is not reused.

## Build day: two tracks

Two agents work in parallel, each in its own worktree. Hours are from the start of the build (estimates).

| Hours | Track A: environment and agents | Track B: tables, harness, and analysis |
|---|---|---|
| 0–1 | W0e, W1 (one agent; the other waits) | |
| 1–3.5 | W2, W4 | W21, W12, then W15 against fake data |
| 3.5–6 | W5, then W7 | W6 once W5 lands, then W13 |
| 6–7 | M1 | W14, then M2 and checkpoint C1 |
| 7–7.5 | | W18: E1 and baselines |
| 7.5–8 | | W20 and checkpoint C2 |

**What could slip.** A failed check at C1 means debugging before any experiments run. With the tables ready-made, the likely causes are the environment, the state builder, or the learners, all of which have exact tests.
