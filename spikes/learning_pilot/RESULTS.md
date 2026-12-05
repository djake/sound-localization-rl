# Learning pilot: tabular Q-learning and SARSA on the formula environment

**Date:** 2026-11-17 · **Status:** throwaway spike. Inputs for the team to weigh, not decisions. Nothing here is a reportable result: it all runs on the formula front end (OQ20), not on a room table.

## So what (plain language)

- **Tabular learning works here, and fast.** With sensible settings, Q-learning and SARSA match the hand-written check rule at σ = 20 µs within 7,000-65,000 training episodes, and with the richer memory (Option B) they beat every hand-written rule at σ = 80 µs. The earlier Monte Carlo pilot's "still at 500 after 10,000 episodes" looks like a settings problem: Q-learning with initial values of 0 and a small step size got stuck the same way, and optimistic initial values fixed it. (Monte Carlo itself was not rerun.)
- **How much the agent remembers decides what it can learn** (OQ2). Reading-only (S0) learns exactly the no-memory rule and stops there. Adding "have I turned yet?" (S1) is enough *in principle* but learns unreliably. Option A matches the check rule at low noise. Only Option B learns to listen more when noise rises, which is what H3 needs.
- **The front-back check is learnable from uniform random starts** (H2, OQ18). Every seed of S1, A and B turns before declaring when its first reading is centered, at both noise levels. Its value is small, as FINDINGS.md predicted (about 24 points of 989).
- **Q-learning vs SARSA is not a big difference for A and B** (OQ3). SARSA listened somewhat less (clearly so only for Option A at σ = 80), but its returns with A and B were equal or 1-2 points higher. The "SARSA undervalues listening" worry shows up as a small effect on behavior and none on score. With S1 at σ = 20, SARSA was worse (median 962 vs 966, and more seeds stuck below the no-memory rule).
- **A run costs seconds, not minutes** (OQ8). 400,000 training episodes with 97 evaluation passes took 14-20 s on one core of a busy laptop, about 0.25-0.33 core-minutes, against the team's assumed 1-10. The 256-run grid took 21 minutes on 3 cores. Compute will not limit seeds for tabular agents.
- **Learned cells vary little between seeds, so 8-16 seeds suffice for big differences; small ones need more.** For cells that learned, the seed-to-seed spread of final return was 0.1-5 points. Telling apart cells 5 points apart needs about 3 (σ 20) to 10 (σ 80) seeds; 2 points apart needs 18-58. Cells that learn unreliably (S1) spread by 17-107 points.
- **What to watch:** greedy policies that loop ("listen" forever) and collapse to −50, and agents parked at 499 (declare at once). Both were common with untuned settings and were removed by optimistic initial values plus decaying step size and exploration.

**What this does not show.** Everything is on the formula, where readings have no reverb and the room's faint front-back cue is absent. Evaluation used 1,000 episodes on the validation split; absolute returns are about ±2-7 points from the 40,000-episode values (see the rule baselines). Hyperparameters were chosen on S1, A and B with 3 seeds and then used for all cells, so S0's numbers might move a little with its own tuning (unlikely to matter: it reaches its ceiling).

## The question

Can plain tabular learners (Q-learning and SARSA) learn this task in a reasonable budget, and what does the answer imply for the open decisions: how much the agent should remember (OQ2), which algorithms (OQ3), how big the training budget is (OQ8), and whether the front-back check is learnable (H2, OQ18)? Section 3 of [`../hw3_formula/FINDINGS.md`](../hw3_formula/FINDINGS.md) ran a Monte Carlo version of this; this pilot extends it to Q-learning and SARSA, adds a fourth, minimal state, and measures time per run.

## Setup

**A few terms.** An *episode* is one attempt: the source and head start at random, and the agent acts until it declares or uses 50 actions. The *return* is the episode's total reward: 1000 × (1 − error/180°) for declaring, minus 1 per action, so a perfect answer after 10 turns earns 989. *Greedy evaluation* freezes learning and turns exploration off, then plays 1,000 fixed episodes (25 from each of the 40 starting directions), the same 1,000 for every agent and every checkpoint. *Completion* is declaring within one turn (9°) of the source. A *seed* is one independent training run; seeds differ only in their random numbers.

**Environment.** Built fresh from [environment.md](../../spec/components/environment.md), [grid_and_seeding.md](../../spec/components/grid_and_seeding.md) and [interfaces.md](../../spec/components/interfaces.md), with the formula front end only: reading = (b/c)·sin φ in µs (b = 0.18 m, c = 343 m/s) plus σ × the episode's pre-drawn standard normals. Reward 1000·(1 − Δθ/π) on declaring, −1 per action, 50-action limit, γ = 1. Seeding follows the component file's exact recipe; training uses `seed`, evaluation uses `eval_seed = 20261116` on the `"val"` split.

**Checks that pass** (`check.py`, all 13): AT2, AT3 (six agents including learners with different exploration rates see identical starts and readings), AT7, AT8 items 1-5, AT9, AT15 (oracle mean over all 1,600 start cells 989.000, declare at once 499.000, fifty listens −50, one step off 949), AT16 items 1-4, AT17 (noise mean −0.21 µs, sd 20.09 µs over 20,000 episodes), AT18, plus the state builders and the hand-written rules.

**Agent states** (all use the five bins of §4.4: edges ±40 and ±260 µs):

| State | What it holds | Table size (reachable) |
|---|---|---|
| S0 | Bin of the current reading only | 5 (5) |
| S1 | S0 plus one bit: "have I turned yet?" | 10 (10) |
| A | §4.7 Option A: current bin, previous bin or none, previous action or none | 120 (80) |
| B | §4.7 Option B: bin of the mean reading at this heading, listens here (cap 3), bin of the mean at the previous heading or none, last turn direction or none | 360 (220) |

Exact definitions, including choices the spec leaves open, are in [`scaffold/states.py`](scaffold/states.py) and the spec-feedback list below.

**Algorithms (throwaway, AI-written).** Tabular Q-learning and SARSA, ε-greedy, γ = 1. Q-learning updates toward reward + the best next value; SARSA toward reward + the value of the action it will actually take next (including exploratory ones). A terminal step (declare or timeout) updates toward the reward alone.

**Hand-written targets on the same 1,000 evaluation episodes** (from `results/baselines.json`; 40,000-episode values in brackets):

| σ (µs) | Declare at once | No memory | Check | Check + 2 readings | Oracle |
|---|---|---|---|---|---|
| 20 | 499.0 | 963.8 (963.8) | 988.2 (987.4) | 987.8 (987.7) | 989.0 |
| 80 | 499.0 | 931.4 (927.5) | 951.0 (944.4) | 957.9 (958.3) | 989.0 |

These match FINDINGS.md (963 / 987 / 989 at σ = 20; 928 / 944 at σ = 80 for the larger sample).

## Hyperparameter scan

Small and staged, 200,000 training episodes, 3 seeds (100-102, kept apart from the main grid's seeds), scored on the mean of the last 10 evaluations (last 50,000 episodes) and on the *worst* of those 10 (a stability check). Full tables: `results/scan1_summary.json`, `results/scan2_summary.json` (print with `analyze_scan.py`).

**Stage 1, Q-learning only, ε = 0.1 fixed: step size α ∈ {0.3, 0.1, 0.03, 0.01, 0.003} × initial Q ∈ {0, 500, 1000}** on S1 (σ 20), B (σ 20), B (σ 80). 135 runs.

- Returns are on the order of 1000 while the step cost is 1, so the initial value matters. **Initial Q = 1000** (just above the best possible 999, so untried actions look good and get tried) was best in all three settings. With Q = 0 and α = 0.003, agents sat at 509-525, the declare-at-once plateau, for the whole 200,000 episodes.
- **Large steps (α 0.3, 0.1) were unstable**: the worst of the last 10 evaluations (median over seeds) ranged from −50 to 830, and the agents listened 3-16 times per episode.
- **Best: α = 0.01, Q = 1000**: B σ 20 late 987.4 (check rule 988.2), B σ 80 948.2 (check 951.0). But S1 collapsed to −50 (every episode timing out) at some evaluation in every setting tried.

**Stage 2, both algorithms, initial Q = 1000: decay of α and ε** (linear over the first 150,000 episodes, then held), adding A (σ 20). 120 runs.

| α | ε | Q-learning S1 / A / B20 / B80 | SARSA S1 / A / B20 / B80 |
|---|---|---|---|
| 0.01 | 0.1 | 707 / 988 / 987 / 948 | 830 / 980 / 976 / 954 |
| 0.01 | 0.3 → 0.01 | 963 / 987 / 987 / 954 | 862 / 988 / 987 / 958 |
| 0.01 → 0.001 | 0.1 | 860 / 988 / 985 / 960 | 820 / 988 / 988 / 956 |
| **0.01 → 0.001** | **0.1 → 0.01** | **986 / 988 / 986 / 959** | **942 / 987 / 988 / 960** |
| 0.03 → 0.001 | 0.3 → 0.01 | 844 / 988 / 987 / 960 | 943 / 988 / 988 / 958 |

(median over 3 seeds of the late mean return)

**Chosen for the main grid:** α from 0.01 down to 0.001 and ε from 0.1 down to 0.01, both linearly over the first 200,000 episodes and then held; initial Q = 1000. It was the most even across states and the only setting where Q-learning on S1 came near the check rule; it also removed the late collapses in every cell of the scan (worst late evaluation within 15 points of the late mean). The cost of decay: it forces curves to flatten after 200,000 episodes whether or not learning is finished, so "levels off" below partly reflects the schedule.

## Reproduce

From the repo root (path has a space, so quote it when you `cd`):

```sh
.venv/bin/python spikes/learning_pilot/check.py                      # 13 checks, about 30 s
.venv/bin/python spikes/learning_pilot/run_experiment.py baselines   # hand-written rules, about 30 s
.venv/bin/python spikes/learning_pilot/run_experiment.py scan1       # 135 runs, about 6 min on 3 workers
.venv/bin/python spikes/learning_pilot/run_experiment.py scan2       # 120 runs, about 6 min
.venv/bin/python spikes/learning_pilot/run_experiment.py timing      # single process, about 2 min
.venv/bin/python spikes/learning_pilot/run_experiment.py main        # 256 runs, about 21 min on 3 workers
.venv/bin/python spikes/learning_pilot/analyze_scan.py scan1         # (and scan2)
.venv/bin/python spikes/learning_pilot/analyze_main.py               # tables, figures, compact results
```

Runs write one JSON each to `results/<group>/` (git-ignored, about 20 MB) and are skipped if already present. The committed compact copies are `results/main_summary.json`, `results/main_curves.npz` (every learning curve and final Q-table), `results/scan*_summary.json`, `results/baselines.json`, `results/timing.json`.

**Versions and machine:** Python 3.12.11, numpy 2.5.4, scipy 1.18.1 (used only for one significance test), matplotlib 3.11.2. Apple M3 Pro (11 cores), macOS (Darwin 24.6.0), shared with two other agents' jobs during every run (load average 3-9), so timings are upper bounds for a quiet machine.

**Main grid:** {Q-learning, SARSA} × {S0, S1, A, B} × σ ∈ {20, 80} µs × 16 seeds (0-15) × 400,000 training episodes, with greedy evaluation every 1,000 episodes up to 20,000 and every 5,000 after (97 passes per run). Nothing was cut: the time budget allowed 16 seeds instead of the 8 asked for.

## Findings

Terms used in the tables: **reach** = the first evaluation point at which the mean of five consecutive evaluations is within 2 points of the target rule's return on the same 1,000 episodes (median across seeds, [fastest-slowest]; "k/16 seeds" if some never got there). **Final** = mean of each run's last 5 evaluations (the last 20,000 episodes), then median across the 16 seeds. "% check" can exceed 100 when the agent beats the rule.

### 1. Episodes needed to reach the hand-written rules, and final returns (measured)

| σ | State | Algorithm | Reach no-memory | Reach check | Final (median) | Seed sd | % oracle | % check |
|---|---|---|---|---|---|---|---|---|
| 20 | S0 | Q | 11k [2k-130k] | never | 963.8 | 0.0 | 97.5 | 97.5 |
| 20 | S0 | SARSA | 15k [2k-125k] | never | 963.8 | 29.4 | 97.5 | 97.5 |
| 20 | S1 | Q | 15/16 seeds; 6k [2k-90k] | 7/16 seeds; 6k [2k-65k] | 966.3 | 17.3 | 97.7 | 97.8 |
| 20 | S1 | SARSA | 13/16 seeds; 55k [4k-105k] | 5/16 seeds; 90k [5k-335k] | 961.6 | 107.2 | 97.2 | 97.3 |
| 20 | A | Q | 3k [1k-12k] | 7k [2k-25k] | 987.7 | 3.8 | 99.9 | 100.0 |
| 20 | A | SARSA | 8k [6k-17k] | 14k [6k-90k] | 988.1 | 0.3 | 99.9 | 100.0 |
| 20 | B | Q | 8k [6k-35k] | 65k [35k-125k] | 987.5 | 0.4 | 99.9 | 99.9 |
| 20 | B | SARSA | 20k [18k-45k] | 30k [25k-55k] | 987.7 | 0.1 | 99.9 | 100.0 |
| 80 | S0 | Q | 7k [1k-50k] | never | 931.4 | 0.0 | 94.2 | 97.9 |
| 80 | S0 | SARSA | 3k [2k-105k] | never | 931.4 | 0.0 | 94.2 | 97.9 |
| 80 | S1 | Q | 15/16 seeds; 6k [4k-85k] | never | 930.1 | 43.0 | 94.0 | 97.8 |
| 80 | S1 | SARSA | 14/16 seeds; 4k [3k-110k] | 2/16 seeds; 105k [40k-170k] | 932.6 | 38.6 | 94.3 | 98.1 |
| 80 | A | Q | 6k [4k-11k] | 14/16 seeds; 68k [7k-125k] | 948.0 | 5.4 | 95.9 | 99.7 |
| 80 | A | SARSA | 9k [7k-20k] | 12/16 seeds; 40k [16k-115k] | 951.9 | 3.7 | 96.2 | 100.1 |
| 80 | B | Q | 18k [11k-25k] | 25k [12k-65k] | 958.2 | 4.0 | 96.9 | 100.8 |
| 80 | B | SARSA | 20k [16k-35k] | 25k [17k-45k] | 959.8 | 2.0 | 97.0 | 100.9 |

Targets: σ = 20: no memory 963.8, check 988.2, oracle 989.0. σ = 80: no memory 931.4, check 951.0, check + 2 readings 957.9, oracle 989.0.

![Learning curves at sigma 20](results/fig_learning_curves_sigma20.png)
![Learning curves at sigma 80](results/fig_learning_curves_sigma80.png)

- **S0 converges to exactly the no-memory rule** (963.8 and 931.4, the same 10.56 and 11.64 actions per episode), as it must: with only the current bin it cannot tell "not turned yet" from "turned". Every seed but one ends there.
- **A reaches the check rule fastest at σ = 20** (7k-14k episodes median) and ends level with it. At σ = 80 it ends 3 points below (Q) to 1 point above (SARSA) the check rule, below check + 2 readings.
- **B is the only state that beats every hand-written rule at σ = 80** (958-960 vs check + 2 readings 957.9 and check 951.0), using about 25,000 episodes to pass the check rule. At σ = 20 it is slower than A to reach the check rule (30k-65k) but ends at the same place.
- **S1 never reaches the check rule reliably.** Final returns are bimodal: at σ = 20 with Q-learning, 6 of 16 seeds end at 987-988 (the check rule's level) and the other 10 at 940-967. Inspecting one failed Q-table (seed 0) shows the error: the first-step "reading slightly right, not turned yet" state picks the wrong turn direction, which costs only 1-2 points on most starts but sends a source just behind-right to dead behind, where it is then declared wrongly. See finding 7 for why this is hard for one-step learners.
- **Within the budget, the cells that never reached the check rule are S0 (by construction) and S1** (except a few seeds). All A and B cells reach the no-memory rule within 20,000 episodes (median) and the check rule within 70,000 (median), except 2-4 seeds of A at σ = 80.
- **Levelling off:** every A and B cell is flat over the last 200,000 episodes (median curve moves less than 3 points). Part of that is the decay schedule, which freezes learning after 200,000 episodes.

### 2. Is the front-back check learned? (measured)

| σ | State | Completion, source dead ahead | Completion, source dead behind | Turns before declaring when first reading is centered | Greedy first action when first reading is centered (16 seeds) |
|---|---|---|---|---|---|
| 20 | S0 (Q / SARSA) | 1.00 / 1.00 | 0.04 / 0.04 | 0% / 0% | declare 16 / 15 |
| 20 | S1 | 1.00 / 1.00 | 1.00 / 1.00 | 100% / 100% | turn 16 / 16 |
| 20 | A | 1.00 / 1.00 | 1.00 / 1.00 | 100% / 100% | turn 13, listen 3 / turn 14, listen 2 |
| 20 | B | 1.00 / 1.00 | 1.00 / 1.00 | 99-100% | turn 16 / turn 14, listen 2 |
| 80 | S0 | 0.96 / 0.96 | 0.48 / 0.48 | 0% / 0% | declare 16 / 16 |
| 80 | S1 | 0.96 / 0.96 | 0.66 / 0.68 | 92-100% | turn 15, listen 1 / turn 16 |
| 80 | A | 0.98 / 0.96 | 0.80 / 0.84 | 100% | turn 11, listen 5 / turn 10, listen 6 |
| 80 | B | 1.00 / 1.00 | 0.92 / 0.96 | 95-100% | turn 7, listen 9 / turn 7, listen 9 |

(medians across seeds; hand-written rules for comparison, dead behind: no memory 0.04 / 0.48, check 1.00 / 0.68, check + 2 readings 1.00 / 0.80 at σ = 20 / 80.)

- **Yes, with uniform random starts.** Every seed of S1, A and B learned to turn before declaring when its first reading was centered (92-100% of such episodes per seed). At σ = 20 every A and B seed completes the dead-behind start every time; S1 does in 29 of 32 seeds (3 SARSA seeds turn and then still declare facing the wrong way). S0 declares straight away, as expected, and fails dead behind.
- **At σ = 80, B handles dead-behind best** (0.92-0.96, better than any hand-written rule), and the greedy policy in "first reading centered" usually **listens first** (9 of 16 seeds per algorithm). A listens first in 5-6 of 16. That is the check combined with evidence gathering.
- The check was learned quickly, despite OQ18's concern about rarity: at σ = 20, in every A and B cell, completion on the dead-behind start was already 100% (median) in the evaluations where the curve first reached the check rule. At σ = 80 it kept improving afterwards (B: about 0.84 then, 0.92-0.96 at the end).

### 3. Do agents listen more at σ = 80? (measured)

Mean listens per evaluation episode (median across seeds; per-seed values in `main_summary.json`):

| State | Q σ 20 → σ 80 | SARSA σ 20 → σ 80 | Listens on the dead-behind start, σ 80 (Q / SARSA) |
|---|---|---|---|
| S0 | 0 → 0 | 0 → 0 | 0 / 0 |
| S1 | 0 → 0 | 0 → 0 | 0 / 0 |
| A | 0.14 → 0.78 | 0.11 → 0.22 | 1.6 / 0.7 |
| B | 0.99 → 5.98 | 1.09 → 5.25 | 8.9 / 6.8 |

For scale: check + 2 readings listens 1.06 / 1.82 times per episode at σ 20 / 80; check + 3 readings 2.13 / 3.79.

- **Only B learns to listen substantially more under noise** (about 6 times more), and that listening pays: it is what lifts B above every hand-written rule at σ = 80. B listens most where it matters, on centered starts (8.9 listens on dead-behind for Q-learning).
- **A barely listens more**, because it only remembers the last two readings, so a third listen adds nothing it can use (the OQ2 concern, now measured). **S0 and S1 cannot use listening at all**: a listen returns them to the same kind of state with no record of what they heard.
- B also listens about once per episode at σ = 20, where listening does not pay; that costs it under 1 point against the check rule.
- This is the H3 pattern on the formula environment. Whether it survives the room table is untested.

### 4. Q-learning vs SARSA (measured, with a rank test across 16 seeds)

| Cell | Listens Q / SARSA (mean) | p | Final return Q / SARSA (mean) | p |
|---|---|---|---|---|
| A, σ 20 | 0.21 / 0.11 | 0.18 | 986.8 / 988.0 | 0.04 |
| A, σ 80 | 0.82 / 0.29 | 0.006 | 948.8 / 950.1 | 0.34 |
| B, σ 20 | 1.00 / 0.93 | 0.72 | 987.5 / 987.7 | 0.03 |
| B, σ 80 | 5.31 / 4.95 | 0.28 | 956.9 / 959.2 | 0.12 |
| S1, σ 20 | 0 / 0 | - | 968.9 / 907.6 | 0.05 |

(p from a Mann-Whitney test between the 16 seeds of each algorithm; a rough guide, not a correction for many comparisons.)

- **SARSA listens a little less in every cell that listens**, clearly so only for A at σ = 80 (0.29 vs 0.82). This is in the direction of the spec's worry (SARSA prices in its own exploratory mistakes, which makes a listen look less valuable), but it did **not** cost SARSA return: with A and B its final returns are equal or 1-2 points higher, and its seed spread is smaller (B σ 80: sd 2.0 vs 4.0).
- A plausible reason (inferred, not tested): exploration decays to ε = 0.01 by 200,000 episodes, so by the end SARSA and Q-learning learn almost the same thing. With constant ε = 0.1 the gap could be larger.
- Speed differs by state: Q-learning reaches the targets faster with A (7k vs 14k to the check rule at σ = 20), SARSA faster with B (30k vs 65k).
- SARSA was clearly worse only with S1, where both are unreliable.

### 5. Time per run (measured)

Single process, seconds per 100,000 training episodes (`results/timing.json`; machine shared with other jobs):

| State | Training only | With evaluation (37 passes of 1,000 episodes) |
|---|---|---|
| S0 | 3.1-4.2 | 5.1-5.8 |
| S1 | 2.5-3.2 | 3.4-4.2 |
| A | 2.4-2.9 | 3.4-4.1 |
| B | 2.8-3.5 | 4.0-4.8 |

(Ranges over the two algorithms and two noise levels. S0 ran first while the machine was busiest; its higher numbers are probably load, not the state.)

- One evaluation pass (1,000 greedy episodes) takes 0.03-0.04 s.
- **A full main-grid run (400,000 episodes, 97 evaluation passes) took 14-20 s** (median per cell; 3 runs in parallel on a busy machine): **about 0.25-0.33 core-minutes**, 3-40 times less than the team's assumed 1-10 core-minutes. The whole grid of 256 runs used 64 core-minutes, 21.5 minutes of wall time on 3 workers.
- About 60% of a typical episode's time is the per-episode seeding recipe (10.9 µs of 17.9 µs for an 11-action episode). The table front end should add little (one array lookup per step), but that is untested.
- A hand-written learner in plain Python should run at similar speed; one using numpy per step could be several times slower.

### 6. How much do seeds differ? (measured, then inferred)

- **Cells that learned are tight.** Seed-to-seed sd of final return: 0.1-0.4 points for A and B at σ = 20 (except one Q-learning A seed at 973 that pulled the sd to 3.8), 2-5.4 points at σ = 80. S0 is exactly 0 (every seed learns the same deterministic rule), apart from one SARSA seed that settled on a different rule (846).
- **Cells that learn unreliably are wide:** S1 has sd 17-107 points, with bimodal outcomes.
- Note that every seed and checkpoint is scored on the same 1,000 evaluation episodes, so these spreads contain training differences only, not evaluation sampling noise. The evaluation set itself is worth about ±2 (σ 20) to ±7 (σ 80) points relative to the 40,000-episode values, the same for every agent.
- **Seeds needed** (inferred, for an 80%-power, 5%-level comparison of two cells' mean final return, using the median sd of cells that learned: 2.1 at σ 20, 3.8 at σ 80):

  | Difference to detect | σ 20 | σ 80 |
  |---|---|---|
  | 25 points (no memory vs check) | 1 | 1 |
  | 10 points | 1 | 3 |
  | 5 points | 3 | 10 |
  | 2 points | 18 | 58 |

  So **8 seeds are enough for differences of 5-10 points; 30 seeds resolve about 3 points at σ = 80; telling A from B at σ = 20 (well under 1 point apart) is not a meaningful goal.** For unreliable cells such as S1 the useful measure is the share of seeds that succeed, which needs many more seeds (with 16 seeds a success share has a standard error of up to about 12 percentage points).

### 7. Learning stability (measured, explanation inferred)

- **The 499 plateau ("declare at once") is short with optimistic initial values.** Median first evaluation above 600: 2,000-10,500 episodes in every cell. In the scan, with initial Q = 0 and small steps, agents stayed at 509-525 for all 200,000 episodes, which reproduces the Monte Carlo pilot's symptom.
- **Collapse to −50 (every evaluation episode timing out) was common with constant step size**, worst for S1: in the scan, S1 hit −50 at some late evaluation in every constant-α setting. The mechanism (inferred from Q-tables): when "listen" (or turning inside a wide bin) leads back to the same tabular state, the one-step target says the action is worth exactly 1 point less than the best action. A 1-point gap is far smaller than the jitter in Q-values from declaration rewards that differ by hundreds of points, so the greedy choice flips back and forth, and when it lands on "listen" in a self-looping state, the greedy policy listens until the 50-action limit.
- **The same 1-point-gap effect explains S1's unreliability.** In a coarse state a wrong move often costs only 1-2 extra steps, which one-step learners struggle to see through the noise, while its rare catastrophic consequences (a source swept to dead behind) are diluted across the many starts sharing that state.
- **With the chosen schedule (step size and exploration decaying), late collapses became rare:** after 100,000 episodes, evaluations more than 50 points below the no-memory rule were 0-3 of 976 per cell for A and B, but 1-438 of 976 for S1 (1 for Q-learning at σ = 20, 438 for SARSA at σ = 20) and 6-87 for S0.
- **SARSA with S0 at σ = 20** produced one seed that settled on "turn when centered, declare one step off" (846). It is a stable but worse policy, a reminder that decaying exploration can lock in a local optimum.

## Limits

- **Formula only.** No reverb, no lookup-table sampling, no room front-back cue. Results are for shaping decisions and setting budgets, not for the report (OQ20).
- **One hyperparameter setting for every cell**, chosen with 3 seeds on S1, A and B. The decay schedule (fixed at 200,000 episodes) shapes when curves flatten. S0 was not in the scan.
- **Two noise levels, one bin layout, one reward.** σ = 40 and 160, other bin edges (OQ7), and the proposal's reward were not run.
- **Throwaway learners.** The team's own implementations will differ in details (tie-breaking, schedules) that the S1 results show can matter.
- **Validation split, 1,000 episodes.** No separate final test pass on the trained agents was made.
- **Training starts uniform only** (OQ18's alternatives untested).

## The agent interface (for hand-written algorithms)

The training loop and the evaluation know an agent only through four methods, defined in [`scaffold/agent_api.py`](scaffold/agent_api.py). The hand-written rules in [`scaffold/baselines.py`](scaffold/baselines.py) and the throwaway learners both implement it, so a team member can write an algorithm against it without touching the rest.

One episode, as the harness drives it:

```python
obs_us = env.reset(split, episode_idx)       # first reading, in microseconds
agent.begin_episode(obs_us, greedy)          # greedy=False: training; True: evaluation
done = False
while not done:
    action = agent.act()                     # 0 turn left, 1 turn right, 2 listen, 3 declare
    obs_us, reward, done = env.step(action)
    agent.observe(reward, obs_us, done)      # obs_us is None when done
```

| Method | Contract |
|---|---|
| `begin_episode(obs_us, greedy)` | Called once per episode with the first reading. `greedy=True` means evaluation: no exploration, **no learning, and no draws from the agent's random generator**, so how often we evaluate can never change what is learned. |
| `act() -> int` | The action for the current step. Called exactly once per step. |
| `observe(reward, obs_us, done)` | The result of the last action. If `done` is true, `obs_us` is `None` and nothing follows: there is no next state to bootstrap from. `done` comes either from declaring or from the 50th action (timeout); the agent can tell which from its own last action. |
| `policy_table()` (optional) | Plain lists for saving the policy to JSON (R2). |

The agent never sees the heading, the source or the step counter.

**State builders are separate from learning rules.** [`scaffold/states.py`](scaffold/states.py) turns readings and actions into one integer, so a tabular algorithm needs only a table of `n_states × 4` numbers:

```python
sb = make_state_builder("S1")     # "S0", "S1", "A" or "B"
s  = sb.reset(obs_us)             # state for the first reading
s2 = sb.update(action, obs_us)    # state after an action and the reading it returned
sb.n_states, sb.describe(s2)      # table size; readable label for a state
```

The throwaway learners ([`throwaway_algorithms/tabular_td.py`](throwaway_algorithms/tabular_td.py)) are about 120 lines on top of this. Nothing in `scaffold/` imports them; only `run_experiment.py` and `check.py` connect the two.

## Spec feedback: what was unclear, wrong or missing

Each item: where, the problem, and what this pilot did. Items 1-6 matter most for the agents component file.

**spec.md §4.7 (agent state)**

1. **Option A's action slot is ambiguous.** "Previous action or none" with 4 actions plus none would give 150 states; the stated size 120 = 5 × 6 × 4 only works if declare is dropped (it ends the episode, so it can never be a previous action). *Chose:* {none, turn left, turn right, listen}, 120 entries. Also, only **80 of the 120 can ever occur**: "previous bin = none" and "previous action = none" happen together, on the first step only. Say both in the spec.
2. **Option B is under-defined.** Not stated: (a) whether "at the current heading" means since the last turn or every visit to that heading; (b) whether the reading heard on arriving counts toward the mean (it is the first reading there, but it came from a turn, not a listen); (c) whether the mean keeps averaging after the listen count hits its cap of 3; (d) what "mean at the previous heading" means if the agent turned away and back. *Chose:* since the last turn; the arrival reading counts; the mean keeps using every reading while the count stays at 3; "previous" is the final mean before the last turn. Size: 5 × 4 × 6 × 3 = 360, but **only 220 can occur** (previous bin is none exactly when last turn is none). The "~360" in the table should say so.
3. **What the state is on the first step** is not stated for any option. *Chose:* A and B use their "none" slots; S1 starts with "not turned"; every option includes the first reading. All four builders give the same index (2) to "first reading centered, nothing else known", which makes the H2 check easy to read off a Q-table.
4. **There is no agents/harness interface yet.** The pilot had to invent one (above). Points the agents file should fix: `observe` is called on the terminal step with `obs_us = None`; evaluation mode must not learn and must not draw from the agent's random stream (otherwise the evaluation schedule changes training, breaking R5's spirit); how greedy ties are broken (*chose:* lowest action code, no randomness).
5. **Timeout: terminal or truncated?** At the 50-action limit the environment says `done`. For a learner this is a real question: treat it as the end (no future value) or as a cut-off (bootstrap from the last state)? With a state that does not include the step count, "end" is the consistent choice. *Chose:* terminal, no bootstrap. The spec should say which.
6. **Greedy evaluation can loop forever.** Listening (and, for coarse states, turning inside a wide bin) often returns the agent to the same tabular state, so a greedy policy whose best action there is "listen" repeats it until the 50-action limit. This is behind most of the collapses to -50 seen in the scan (finding 7). The spec should decide whether evaluation stays purely greedy (honest, but brittle) or uses a tiny ε, and whether timeouts are reported separately (this pilot reports the timeout rate).

**spec.md §4.9 (baselines) and §4.8 (evaluation)**

7. **Check rule, centered first reading:** the rule must turn, but which way is not stated. *Chose:* toward the sign of the reading (left if ≥ 0). **Check + k:** not stated whether the k readings are gathered only on the first centered reading or at every heading where the reading looks centered, and whether "k readings" includes the one already heard. *Chose:* at every new heading whose first reading is centered; k readings including the arrival reading (k − 1 listens).
8. **The success-bar target should be computed on the same evaluation set as the agent.** On the 1,000-episode validation set the check rule scores 988.2 (σ = 20) and 951.0 (σ = 80); on 40,000 test episodes it scores 987.4 and 944.4. At σ = 80 the 1,000-episode set happens to favor the rule by 7 points, more than the margin OQ17 is trying to set. This pilot compares every agent to the rules' scores on the same 1,000 episodes.
9. **Because `eval_seed` is shared, every checkpoint and every seed sees the identical validation set.** That is good for paired comparisons, but choosing a checkpoint by validation score and then reporting the same score is optimistic; the final number should come from `"test"`. Worth one sentence in §4.8.
10. **"Validation every N training episodes" has no N** (OQ8). Evaluations are cheap here (about 0.03-0.04 s per 1,000-episode pass), so this pilot used every 1,000 episodes up to 20,000, then every 5,000.

**environment.md, grid_and_seeding.md, interfaces.md**

11. **AT15 item 1 needs to start an episode in a chosen cell**, but `reset(split, episode_idx)` only offers seeded random starts. The check script searches episode indices until each of the 1,600 cells turns up. A test-only way to set the start (or a `start_rule` hook) would be cleaner.
12. **`hidden_state()` contents differ between files:** interfaces.md lists heading, source and raw reading; environment.md adds t. *Chose:* all four.
13. **Order of the step-limit and declare checks is implicit.** If the 50th action is a declare, it earns the declaration reward (environment.md's step order gives that, but AT15 does not test it). Worth one line and one test.
14. **The formula front end's constants are not named in the file** (b, c, and whether the `formula_itd_us` signature takes indices or radians). *Chose:* b = 0.18 m, c = 343 m/s, indices in, µs out (+524.8 µs at 90° left; 82.1 µs one step off center).
15. **AT8 item 6 needs recorded values.** Recorded here for numpy 2.5.4: seed 7, `"train"`, episode 3 gives a = 20, b = 39, u[0] = 0.344005958313, z[0] = −0.068573534509.
16. **Speed: per-episode seeding dominates.** Building a fresh `SeedSequence` and generator for every episode, as the recipe requires, took 10.9 µs of a 17.9 µs check-rule episode (61%) on the formula front end. It is still fast enough (finding 5), so no change is needed, but the "steps per second" figure the environment tests are asked to print (environment.md §4) will mostly measure seeding, so it should be reported per episode too.
17. **The run config has no home for agent settings** (step size, exploration and their decay, initial values, state option). Expected in the agents file; noting that R1 is not yet satisfiable.

**Design notes for the open questions (from the results, not ambiguities)**

18. **OQ2 / OQ7: coarse bins plus a step cost of 1 make one-step learning fragile.** When an action leads back to the same tabular state (listen in any state that does not count listens; a turn inside a wide bin), the one-step target values it at exactly 1 point below the best action, whatever its true long-run cost. That 1-point gap is buried under Q-value noise from declaration rewards that vary by hundreds of points (finding 7). States that record listens or the last turn (A, B) suffer much less. Worth weighing when the state and the bins are frozen.
19. **OQ8 / §4.10: the training budget can be set now for tabular agents on the formula:** 200,000-400,000 episodes per run with the decay schedule used here is enough for every A and B cell to level off, at about 0.3 core-minutes per run. The room table should be rechecked, but the budget is unlikely to be the constraint.
20. **OQ17: the margin for "matching the check rule" can be small.** For A and B at σ = 20, final returns sit 0.1-0.7 points below the check rule with a seed sd of 0.1-0.4 (3.8 for A with Q-learning, from one outlier seed), so "within 2 points" is a demanding but achievable bar; at σ = 80 the seed sd is 2-5 points and the evaluation set itself moves the rule by about 7, so the margin has to be set there.

**Things that held up:** the action codes, the sign convention, the seeding recipe (AT3 and AT8 pass with six different agents, including learners with different exploration rates), the balanced start rule (AT9), and the reward and ending rules (AT15: oracle 989.000, declare-at-once 499.000, fifty listens −50, one step off 949, over all 1,600 start cells).
