# Tasks and build order

*Status: Draft. Step 5 of the plan in [README.md](README.md).*

This turns the spec and the seven component files into ordered tasks. Coding agents build the scaffolding; the team writes the learning algorithms (D24). The order builds a **thin slice first**: a fast end-to-end pipeline on the formula front end. Then real acoustics, then the full harness, then the experiments.

Task IDs (W1…) are local to this file and are not reused.

## Ground rules for every task

- **Inputs:** the coding agent is given `spec.md`, the task's component file, and the acceptance tests it must pass. It builds only from **Frozen** sections. If it hits something the spec doesn't answer, it stops and raises an open question; it does not guess.
- **One task, one pull request,** on its own branch, reviewed by the team. Tests are named after their acceptance test (`test_at15_...`).
- **Done** means its acceptance tests pass in CI and the team has approved the PR.
- **No learning code outside `soundloc/agents/throwaway/`** until the team's learners exist.
- The spikes' scaffolding (`spikes/ild_window/scaffold/`, `spikes/head_ild_pilot/common.py`) is a tested reference, not code to copy unchanged.

## Phase 0: before any code

| Task | What | Who | Blocks |
|---|---|---|---|
| W0a | Review #20 and the component files. Move sections to Agreed, then Frozen. | Team | Everything |
| W0b | Settle OQ22 (one-reading front/back at 50 ms) and choose HO4. A spike is running. | Claude, then team | Freezing §2 and §4.2 |
| W0c | Settle OQ17 (the matching margin and headline metric) | Team | Running E1 (W19) |
| W0d | Decide what happens to `sim/` (OQ12) | Jake | W1 |
| W0e | Repository setup: `pyproject.toml` to Python 3.11, pin numpy and pyroomacoustics 0.10.1, add pytest to CI, ignore `runs/` and `.cache/` | Agent | W1 |

**Sections each phase needs Frozen.** Phase 1: §4.1, §4.4–§4.7, §4.9, §5. Phase 2: §4.2, §4.3, §4.12. Phases 3–5: §2, §3.1, §4.8, §4.10.

## Phase 1: thin slice on the formula front end

Fast to build and test, with no room simulation.

| Task | What | Component file | Tests | Depends on |
|---|---|---|---|---|
| W1 | Package skeleton and config loader | [interfaces.md](components/interfaces.md) §1–§2 | AT14 | W0e |
| W2 | Grid helpers and random streams | [grid_and_seeding.md](components/grid_and_seeding.md) | AT2, AT7, AT8, AT9, AT19 | W1 |
| W3 | Cue function: onset, ITD, ILD | [acoustic_table.md](components/acoustic_table.md) §1 | AT10, AT11, AT21 | W1 |
| W4 | Environment with the formula front end | [environment.md](components/environment.md) | AT3 (items 2–4), AT15, AT16 (items 1–4), AT17, AT18 | W2 |
| W5 | Agent interface, state builders, schedules, baselines, random agent, policy files | [agents.md](components/agents.md) §1–§4, §6, §7 | AT22, AT23, AT25 | W4 |
| W6 | Harness: one episode, one run, metrics | [harness.md](components/harness.md) §1–§4 | AT27 (item 1), AT28, AT29 | W5 |
| W7 | Throwaway Q-learning and SARSA | [agents.md](components/agents.md) §5 | AT24, AT26 | W5 |
| W8 | One learning-curve figure (F3) from a short run | [analysis.md](components/analysis.md) | (none; a visual check) | W6, W7 |

**Milestone M1:** the whole pipeline runs end to end on the formula front end, and AT3 passes with two agents.

## Phase 2: real acoustics

| Task | What | Component file | Tests | Depends on |
|---|---|---|---|---|
| W9 | Table builder and loader, point-mic receiver | [acoustic_table.md](components/acoustic_table.md) §2–§3 | AT1, AT4 (point mics), AT12, AT13 | W3 |
| W10 | Head receiver, named materials, the 100 ms shortcut, source clearance | [acoustic_table.md](components/acoustic_table.md) §2 | AT4, AT5, AT6 on a test room | W9 |
| W11 | Build the nine tables: echo-free, T1–T4, HO1–HO4. Record their SHA-256. Produce F1, F2, and T6 as the E0 check. | [acoustic_table.md](components/acoustic_table.md) | AT6 for every room | W10, W0b |
| W12 | Derive the ILD edge and noise ratio from the training tables, and write them into the base run config | spec.md §4.4 | AT20 | W11 |
| W13 | Table front end in the environment, with multiple rooms | [environment.md](components/environment.md) | AT16 (item 5), AT19, AT3 in full | W11, W4 |

**Milestone M2:** the thin slice runs on the real tables and reproduces the spikes within noise. Targets: the check rule near 988 at σ 20 µs, and the throwaway B + ILD learners near 969–970 at σ 80 µs (Head+ILD pilot, 5 ms ILD window), or the ILD window spike's numbers for 50 ms.

## Phase 3: the full harness

| Task | What | Component file | Tests | Depends on |
|---|---|---|---|---|
| W14 | Experiment runner, resuming, seed statistics, the room-effect test | [harness.md](components/harness.md) §5–§6 | AT27 (items 2–3), AT30, AT31 | W6 |
| W15 | All figures and tables | [analysis.md](components/analysis.md) | AT32, AT33 | W14 |

## Phase 4: the team's learners

Runs in parallel with Phases 2 and 3. It can start as soon as W5 and W6 are merged.

| Task | What | Who | Done when |
|---|---|---|---|
| W16 | Tabular Q-learning and SARSA, written to the boundary in [agents.md](components/agents.md) §5 | **Team** | AT24, AT25, and AT26 pass |
| W17 | Swap the team's learners in and delete `soundloc/agents/throwaway/` (D24) | Agent, team review | On the same 4 seeds at σ 20 and 80 µs, the team's learners end within the seed spread of the throwaway ones |

## Phase 5: experiments

| Task | What | Compute (estimate) | Depends on |
|---|---|---|---|
| W18 | Run E4 and write the chosen settings into the base run config | About 2 core-hours | W12, W14, W17 |
| W19 | Run E1–E3 (the E2 sweep) and the baselines | 3–5 core-hours | W18, W0c |
| W20 | Build the figures and tables, and run the room-effect test | Minutes | W15, W19 |

## The critical path

W0a → W1 → W2 → W4 → W5 → W6 → (W9 → W10 → W11 → W12 → W13) and (W14) → W18 → W19 → W20.

- **The team's learners (W16) start as soon as W5–W6 land.** They are the item most likely to slip, so starting them early matters most.
- **Table builds (W11) are the main compute before the experiments:** about 2.5 core-hours for nine tables, under an hour on 5 workers.
- **Total experiment compute** is about 5–7 core-hours, so an afternoon on the laptop once everything is built.
