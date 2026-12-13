# SARSA (E1) vs Q-learning (E5): how they differ

*Context for whoever works on the project next. Not part of the spec or the report. The team decides what, if anything, goes in the report.*

E5 is E1 with SARSA swapped for Q-learning (D62). Same settings grid (α₀ ∈ {0.01, 0.1} × ε₀ ∈ {0.1, 0.3}), same 30 seeded runs per setting, same episodes. So run *i* of E1 and run *i* of E5 can be compared in pairs. Medians across runs below; "N/30" counts paired runs. p-values come from paired Wilcoxon tests and are not corrected for the number of comparisons.

## The short version

The two agents end up with similar final greedy policies, because ε decays to 0.01 and the two update targets then almost coincide. They differ while exploration is high, in the way the textbook (Sutton & Barto §6.4–6.5, cliff walking) predicts:

| | SARSA | Q-learning |
|---|---|---|
| Learns the value of | the ε-greedy policy it follows | the greedy policy |
| Return while training (exploring) | higher | lower |
| Start-state value vs actual greedy return | about 13–18 below (it prices in exploration) | about 3–4 below |
| Greedy policy while ε is high | stable | often collapses (never declares) |
| Final test scores | slightly better in 3 of 4 settings | slightly better in 1 (α₀ 0.01, ε₀ 0.3) |

## Findings

**1. SARSA earns more while exploring.** Mean return per training episode (`online.py`):

| Setting | Phase | SARSA | Q-learning | SARSA higher |
|---|---|---|---|---|
| α₀ 0.01, ε₀ 0.3 | 0–50k | 615.9 | 455.3 | 30/30 |
| | 50k–200k (ε falling) | 846.8 | 741.4 | 30/30 |
| | 200k–400k (ε = 0.01) | 957.8 | 957.9 | 13/30 |
| α₀ 0.1, ε₀ 0.3 | 0–50k | 633.8 | 464.2 | 30/30 |
| | 50k–200k | 830.1 | 716.7 | 30/30 |
| | 200k–400k | 954.9 | 948.5 | 28/30 |

The ε₀ 0.1 settings show the same pattern with smaller gaps. Q-learning also times out more often during training (e.g., 0.034 vs 0.003 of episodes at α₀ 0.1, ε₀ 0.3, 50k–200k).

**2. Each value table matches its own target policy.** Start-state max Q minus the greedy return the best policy actually earns, on the 1,120 validation episodes (`overestimate.py`): SARSA −13.1 to −17.7 (medians by setting), Q-learning −2.9 to −4.4. Q-learning is closer in 28–30 of 30 paired runs. With γ = 1 and optimistic starting values (1,000), Q-learning's maximization bias does not show up as overestimation here.

**3. Q-learning's greedy policy collapses while ε is high.** We count a "collapse" as a validation pass whose mean return is below 0, i.e., nearly every episode times out (`behaviour.py`):

| Setting | SARSA, 50k–200k | Q-learning, 50k–200k | Q-learning, after 200k |
|---|---|---|---|
| α₀ 0.01, ε₀ 0.1 | 1 | 4 | 0 |
| α₀ 0.01, ε₀ 0.3 | 0 | 30 | 1 |
| α₀ 0.1, ε₀ 0.1 | 1 | 7 | 0 |
| α₀ 0.1, ε₀ 0.3 | 0 | 29 | 0 |

The table counts runs with at least one collapse. In a collapse the greedy policy never declares; it wanders, listening for 48–90% of its actions and turning for the rest. We checked this by retraining one run (E5 α₀ 0.01 ε₀ 0.3 run 0, which reproduced the committed validation returns). It is not a pure "listen forever" loop.

*Why* Q-learning does this and SARSA doesn't is **not established**. A plausible story: Q-learning updates toward the best next action, which can be a still-optimistic (value near 1,000) turn or listen. It rarely follows its greedy policy while ε is high, so the timeouts that policy would cause are not experienced and corrected until ε falls. SARSA's targets use the actions it actually takes, timeouts included. This is the same max-based target that diverged in the DQN spike (`spikes/dqn_compute/RESULTS.md`, on its own branch), but here it recovers.

The test scores do not show these collapses, because the harness tests the best validation checkpoint (`policy_best.npz`).

**4. Final test scores are close; the listening difference is mixed** (`compare_test.py`, `behaviour.py`):

| Setting | Completion S / Q | Return S / Q | Listens per episode S / Q | Error (°) S / Q |
|---|---|---|---|---|
| α₀ 0.01, ε₀ 0.1 | 0.777 / 0.770 | **968.0** / 965.8 | 4.53 / 4.47 | 2.63 / 2.70 |
| α₀ 0.01, ε₀ 0.3 | 0.750 / **0.800** | 967.0 / 967.2 | 3.60 / **5.07** | 3.05 / **2.33** |
| α₀ 0.1, ε₀ 0.1 | **0.736** / 0.706 | **964.8** / 962.2 | 4.19 / 3.73 | 3.10 / 3.43 |
| α₀ 0.1, ε₀ 0.3 | **0.760** / 0.699 | **965.6** / 962.5 | **4.59** / 3.72 | **2.97** / 3.41 |

Bold marks the better (or, for listens, larger) value where the paired difference is clear (p < 0.01).

At α₀ 0.01, ε₀ 0.3, Q-learning listens more and is more accurate, but takes more actions (1.61 vs 1.41 × oracle). That fits the idea that SARSA undervalues listening because it prices in its own later random actions. At α₀ 0.1 the difference reverses, so that idea does not explain the data on its own. One guess, not tested: the small α₀ freezes in what was learned under heavy exploration.

Q-learning also has worse worst-case runs. One run (α₀ 0.01, ε₀ 0.1, run 22) has completion 0.032, return 708 and 38° error. The lowest SARSA completion is 0.56.

## Reproducing

Run everything from the repo root.

- `compare_test.py`, `behaviour.py`: these read the committed `runs/E1_*` and `runs/E5_*` summaries.
  - Command: `uv run python spikes/sarsa_vs_q_learning/compare_test.py`
  - Each takes seconds.
- `overestimate.py`: this loads `policy_best.npz` and replays validation. It takes about 15 s.
- `online.py`: this needs the training logs (`train_summary.npz`), which are gitignored.
  - Rerun both experiments into spare folders first: `rerun.py E1 OUT1 --workers N` and `rerun.py E5 OUT5 --workers N`. Each took about 10 min with 12 workers.
  - Rerunning into `runs/` does nothing in a fresh clone, because the runner skips runs that already have `summary.json`.
  - Then run `online.py OUT1 OUT5`. It checks that both reruns match the committed validation curves (both did: 120/120).
