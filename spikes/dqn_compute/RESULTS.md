# DQN compute spike: how much computing would adding a DQN take?

**Date:** 2026-12-12 · **Status:** throwaway spike. Inputs for the team to weigh, not decisions. Part 1 (speed) is done; part 2 (learning test) waits for a team decision.

## So what (plain language)

- **Computing time won't stop us from adding a DQN.** In standard form (two layers of 64 units, one network update every 4 steps), a DQN run at E1's budget takes about **6 minutes**, against about 1 minute for SARSA. 30 runs of one setting take about **50 minutes** on 8 workers. A full E1-style grid (4 settings × 30 runs) takes about **3 hours**.
- **The most expensive version we'd plausibly use is still an overnight job.** That version is two layers of 128 units, updating every step. It takes about 35 minutes per run, about 5 hours for 30 runs, and about 18 hours for a 4 × 30 grid.
- **The update rate drives the cost.** Updating every 4 steps instead of every step makes training about 3–4× faster, and every 4 steps is the standard DQN setting (Mnih et al. 2015). A larger network roughly doubles the cost.
- **The real unknowns are how many episodes DQN needs and how much tuning it takes, not speed.** Every figure here assumes DQN trains for E1's 400,000 episodes. If it levels off sooner, the cost falls in proportion; if it needs tuning rounds, those multiply it. The learning test (part 2) measures both.

## What was measured

**The DQN** ([`dqn.py`](dqn.py)):
- It's a numpy-only DQN that follows the project's agent interface, so the real harness `run_episode` drives it exactly as it drives SARSA.
- **Inputs:** the SARSA state's five parts as actual values, with no bins and no listen cap (6 inputs).
- **Network:** two ReLU hidden layers and 4 outputs, trained with Adam on a Huber loss.
- **Training:** a replay buffer of 100,000 steps, minibatches of 64, and a target network copied every 2,000 steps. Rewards are divided by 1000, and γ = 1.
- **Exploration:** ε falls from 1.0 to 0.05 over 200,000 episodes.

The settings are standard and untuned. That doesn't matter for speed.

**Checks** ([`check.py`](check.py), all pass):
- Backprop matches finite differences (worst relative error 5e-10).
- The TD loss falls on fixed transitions.
- Greedy episodes change nothing: parameters, buffer and random generator (spec R5).
- The harness drives it through training and validation episodes.

**Speed** ([`speed_test.py`](speed_test.py) → [`results/speed.json`](results/speed.json)):
- E1's environment (rooms T1–T4, σ 80 µs), one BLAS thread per process.
- SARSA was timed alongside on the same machine: one full 400,000-episode run of E1's featured setting.
- Each DQN version was timed over 60,000 training steps after the buffer filled, plus one validation pass of 1,120 greedy episodes.
- Five DQN processes were run at once to measure the slowdown on a busy machine.

| Agent | Training steps/s | Greedy steps/s |
|---|---|---|
| SARSA | 148,490 | 173,210 |
| DQN 2×64, update every step | 6,116 | 90,032 |
| DQN 2×64, update every 4 steps | 20,282 | 90,975 |
| DQN 2×128, update every step | 3,174 | 80,498 |
| DQN 2×128, update every 4 steps | 12,244 | 83,829 |

With 5 processes at once, each DQN process ran 1.57× slower: 6,116 → about 3,900 steps/s.

## Cost at E1's budget

From [`project_cost.py`](project_cost.py) → [`results/projection.md`](results/projection.md). One run is 6.64 million training steps (SARSA's count for 400,000 episodes) plus 2.84 million greedy steps (81 validation passes and the 80,000 test episodes).

| Agent | One run, alone | × SARSA | Wall time on 8 workers: 10 runs | 30 runs | 4 settings × 30 runs |
|---|---|---|---|---|---|
| SARSA (E1) | 1.0 min | 1× | 0.1 h | 0.1 h | 0.5 h |
| DQN 2×64, every step | 18.6 min | 18× | 1.2 h | 2.5 h | 9.3 h |
| **DQN 2×64, every 4 steps** | **6.0 min** | **6×** | **0.4 h** | **0.8 h** | **3.0 h** |
| DQN 2×128, every step | 35.4 min | 35× | 2.4 h | 4.7 h | 17.7 h |
| DQN 2×128, every 4 steps | 9.6 min | 9× | 0.6 h | 1.3 h | 4.8 h |

Wall times assume each process runs at half its solo speed on 8 workers. That is what E1 saw: its runs averaged 75,000 SARSA steps/s on 8 workers, against 148,000 solo here. The laptop has 5 performance and 6 efficiency cores, so 8 workers put some runs on the slower cores.

## What this does not show

- **Whether DQN learns, and how fast.** The cost scales with training episodes. 400,000 is E1's budget, not a DQN measurement. DQN training episodes may also differ in length from SARSA's: early on they are shorter, because a nearly random agent declares quickly.
- **Tuning cost.** Each tuning round costs about one row of the table above.
- **PyTorch speed.** Only numpy was timed. For a network this small, per-call overhead dominates, and PyTorch on a CPU is unlikely to be faster.
- **A quiet machine.** The machine was busy during the test (load average about 12, with other apps running), so these speeds are conservative.

## Part 2 (not run yet): learning test

This waits for a team decision. The proposal is to train DQN runs on E1's validation episodes and record completion and actions relative to the oracle every 10,000 episodes. That shows how many episodes DQN needs to level off, and roughly how close it gets to SARSA.
