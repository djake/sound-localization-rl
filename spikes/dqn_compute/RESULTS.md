# DQN compute spike: how much computing would adding a DQN take?

**Date:** 2026-12-12 · **Status:** throwaway spike. Inputs for the team to weigh, not decisions. Part 1 (speed) is done, and repeated on a second machine. Part 2 (learning test) is done: **the untuned DQN does not learn our task** (see [part 2](#part-2-learning-test-the-untuned-dqn-does-not-learn)). Two approved follow-ups: γ = 0.99 learned only a little, and unstably ([part 3](#part-3-one-follow-up-with-γ--099-some-learning-far-from-sarsa)). γ = 0.8 learned stably, but only to guess, which is the best policy at that γ in our framing ([part 4](#part-4-γ--08-as-in-a-published-dqn-head-orientation-study-stable-but-it-learns-to-guess)). Draft sentences for the report are [at the end](#for-the-report-challenges-of-extending-dqn-to-our-framing-draft). Part 1's costs assume a DQN that learns, so read them as "what it costs once it works."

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

The settings are untuned and mostly standard. That doesn't matter for speed. One of them isn't standard: γ = 1. Mnih et al. use 0.99, and part 2 points to γ = 1 as the likely reason this DQN fails to learn.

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

## Part 1b: speed on a second machine

The same speed test on a second, faster machine with 12 workers ([`results/machine_2/`](results/machine_2/)). The laptop results above are unchanged.

- **Same work, faster.** DQN trains about 1.7× faster than on the laptop, and SARSA about 2.2× faster. SARSA's calibration run took the same 6,635,984 steps, so the setup reproduces.
- **Measured slowdown with 12 DQN processes at once: 1.89×** (10,636 → 5,627 steps/s each). [`project_cost.py`](project_cost.py) now uses this measured slowdown instead of the assumed 2×.
- **The projection held up.** In part 2, with 12 runs at once, each version trained within 25% of its projected speed: the two "every 4 steps" versions about 10% slower, the two "every step" versions 13–25% faster.

| Agent | Training steps/s | Greedy steps/s |
|---|---|---|
| SARSA | 323,926 | 378,164 |
| DQN 2×64, update every step | 10,636 | 171,090 |
| DQN 2×64, update every 4 steps | 36,119 | 171,420 |
| DQN 2×128, update every step | 6,413 | 160,205 |
| DQN 2×128, update every 4 steps | 23,229 | 159,132 |

Cost at E1's budget on this machine, for a DQN that learns ([`results/machine_2/projection.md`](results/machine_2/projection.md)):

| Agent | One run, alone | Wall time on 12 workers: 30 runs | 4 settings × 30 runs |
|---|---|---|---|
| SARSA (E1) | 0.5 min | under 0.1 h | 0.1 h |
| **DQN 2×64, every 4 steps** | **3.3 min** | **0.3 h** | **1.1 h** |
| DQN 2×128, every step | 17.5 min | 1.7 h | 5.5 h |

## Part 2: learning test: the untuned DQN does not learn

### So what (plain language)

- **No DQN version learned anything.** Across all 4 versions × 3 runs × 400,000 episodes, the trained agent never once finished an episode correctly. At every check after training started, it timed out on all 1,120 validation episodes: it kept turning and listening and never declared. SARSA, on the same episodes, completes about 77% and levels off by about 70,000 episodes.
- **So this test can't say how many episodes DQN needs, or how close it gets to SARSA.** Those were its two questions, and they stay open.
- **The cause looks specific and fixable, but fixing it is tuning,** which the handoff says to leave to a team decision. The network's value estimates blew up: it rates "keep going" at about 187,000 when no action in this task can earn more than 1. The likely culprit is γ = 1 (no discounting). With γ = 1, nothing stops overestimates from feeding on themselves. Standard DQN uses γ = 0.99.
- **Computing time is still not the obstacle.** Even these failed runs, which ran 45% more steps than SARSA's because every episode dragged on to the timeout, took 9–38 minutes each with 12 running at once. A round of 3 runs of the cheapest version takes about 10 minutes on this machine.

### What was run

[`learning_test.py`](learning_test.py) ran the four versions from the handoff, with 3 runs each (seeds 0–2), all 12 at once with one BLAS thread each.
- **Settings:** otherwise `speed_test.dqn_settings`, unchanged.
- **Environment and budget:** E1's environment and E1's 400,000 training episodes.
- **Validation:** E1's 1,120 validation episodes, before training and then every 10,000 episodes.
- **Metrics:** computed by the project's own harness code (`write_episode_logs` + `compute_metrics`), so they mean what they mean for SARSA.

The curves are in [`results/learning/<version>/run_NN.json`](results/learning/), and [`analyze.py`](analyze.py) draws the figure and table.

![Learning curves](results/learning/learning_curves.png)

| Agent | Runs | Best completion after training starts | Actions ÷ oracle at best | Final completion (360k–400k) | Episodes to 95% of final | Wall time per run (min) |
|---|---|---|---|---|---|---|
| SARSA, E1 α0 0.01, ε0 0.1 | 30 | 0.794 [0.741–0.847] | 1.57 [1.41–2.28] | 0.772 [0.689–0.831] | 70,000 [20,000–130,000] | 2 [1–3]* |
| DQN 2×64, every 4 | 3 | 0.000 | 4.55 (all timeouts) | 0.000 | — | 9 |
| DQN 2×64, every step | 3 | 0.000 | 4.55 (all timeouts) | 0.000 | — | 26 |
| DQN 2×128, every 4 | 3 | 0.000 | 4.55 (all timeouts) | 0.000 | — | 15 |
| DQN 2×128, every step | 3 | 0.000 | 4.55 (all timeouts) | 0.000 | — | 38 |

Each cell gives the median across runs, with the range in brackets. Every DQN run gave the same value, so their ranges are left out. \*SARSA's wall times come from E1's own runs on the laptop and include the test passes. DQN's are on the second machine with 12 runs at once, and include validation but no test passes. Before training, an untrained network declares now and then by luck (about 2% completion). That pass is left out of "best."

### Why it fails

[`diagnose.py`](diagnose.py) retrains one run exactly (2×64, every 4, seed 0) and reads the network's values at the start of each validation episode ([`results/learning/diagnosis_h64_every4_run_00.json`](results/learning/diagnosis_h64_every4_run_00.json)). On the network's scale, rewards are divided by 1000: declaring while facing the source earns 0.999, and each action costs 0.001.

- **The estimates are far too high.** The network values turning or listening at about 187,000, but the most any episode can earn is 0.999.
- **Declaring is undervalued.** The network values declaring at about −3, but declaring always earns between −0.001 and 0.999.
- **So the greedy agent never declares**, even when it already faces the source. It earns −0.05 on every episode: 50 actions, then a timeout.
- **The blow-up starts early.** By 2,000 training episodes, "keep going" is already valued at about 3, above anything reachable.

This is a known DQN failure, overestimation that compounds through bootstrapping. Discounting (γ < 1) normally caps it, because each step shrinks the estimate a little. With γ = 1, nothing caps it.

Two things make it worse here:
- **The agent has no clock.** It can't see how many actions it has used, so it can't learn that the timeout is coming.
- **Its future states look like its present ones.** Listening again leads to a state much like the current one, so an overestimate of "listen" feeds straight back into itself.

### What this does not show

- **Whether a fixed DQN learns.** The likely fixes, in rough order of how standard they are: γ = 0.99; Double DQN; giving the agent its action count as an input. Each is a tuning or design change. Only γ = 0.99 was tried (part 3). Note that γ < 1 also changes what the agent is optimizing compared with SARSA's γ = 1. The completion and action metrics stay comparable, because they're measured on the environment's own terms.
- **How many episodes a working DQN needs.** Part 1's costs assume E1's 400,000.

## Part 3: one follow-up with γ = 0.99: some learning, far from SARSA

The team approved one bounded follow-up: the cheapest version (2×64, every 4 steps) with the standard γ = 0.99, 3 runs, nothing else changed. γ is now a setting in [`dqn.py`](dqn.py). It defaults to 1, so every earlier result and check is unchanged. Run it with `learning_test.py --versions h64_every4_gamma0.99`.

### So what (plain language)

- **Discounting stopped the blow-up in 2 runs of 3, but the agent still isn't good.** Those two runs began declaring at about 210,000 episodes, once exploration bottomed out. They now point roughly toward the source: mean return 640–810, against SARSA's 969. But they seldom face it exactly: completion peaks at 13% and wobbles between checks, against SARSA's 77%.
- **The third run never declared.** Its values still inflated past anything reachable (about 1.9 against a maximum of 0.999). Discounting capped how far they could grow but didn't prevent the overestimation.
- **Getting DQN near SARSA would take open-ended tuning.** There's no single obvious next setting. Candidates include Double DQN, the learning rate, the exploration schedule, and the inputs (the agent has no clock, and its inputs may be too coarse to pinpoint the exact direction). How many rounds that would take is unknown.

| Agent | Runs | Best completion after training starts | Actions ÷ oracle at best | Final completion (360k–400k) | Mean return at the end | Wall time per run (min) |
|---|---|---|---|---|---|---|
| SARSA, E1 α0 0.01, ε0 0.1 | 30 | 0.794 [0.741–0.847] | 1.57 [1.41–2.28] | 0.772 [0.689–0.831] | 969 | 2 [1–3] |
| DQN 2×64, every 4, γ 0.99 | 3 | 0.054 [0.000–0.131] | 1.68 [1.59–4.55] | 0.037 [0.000–0.091] | 763, 635, −50 | 3 [3–5] |

The γ = 0.99 runs are the green line in the figure above. Their actions ÷ oracle can dip below SARSA's, but that isn't a good sign: they declare quickly and in the wrong direction. The table's "episodes to 95% of final" isn't given for this version, because its curve is too noisy for that measure to mean anything. The wall times ran with only 3 runs at once, so they aren't comparable with part 2's.

### Inside the networks

[`diagnose.py`](diagnose.py) on runs 0 and 2 ([`results/learning/diagnosis_h64_every4_gamma0.99_run_00.json`](results/learning/diagnosis_h64_every4_gamma0.99_run_00.json), [`run_02`](results/learning/diagnosis_h64_every4_gamma0.99_run_02.json)):

- **Run 0, the best:**
  - Its values are sane now: about 0.7, close to the 0.76 it actually earns.
  - But at the start of an episode where it already faces the source, it values declaring at 0.41, when declaring there earns 0.999. It values listening higher (0.74).
  - So it never declares at once, and it isn't precise about the exact direction.
- **Run 2:**
  - Its values are inflated: turning and listening are rated about 1.8–1.9, above the reachable maximum of 0.999.
  - So it never declares, as at γ = 1.

## Part 4: γ = 0.8, as in a published DQN head-orientation study: stable, but it learns to guess

Ledder, Qin and van der Heijden ([arXiv:2409.10048](https://arxiv.org/abs/2409.10048)) trained a DQN to turn a simulated head toward a talker, and it learned well. The team approved one more run of the cheapest version (2×64, every 4 steps) at their γ = 0.8, with 3 runs and the task unchanged.

### So what (plain language)

- **DQN learned quickly and stably, and what it learned is to guess.** In all 3 runs, by about 50,000 episodes, the agent declares on its very first action, wherever it happens to face. Completion is 2.5% (chance: 1 in 40), and the mean return of about 500 is half the maximum.
- **That is the correct answer for γ = 0.8, not a failure to learn.** Our declare reward falls in a straight line with the pointing error, and neighbouring directions are 9° apart. Take an agent one step from the source:
  - declaring now earns 0.95 of the full reward;
  - turning once and then declaring earns γ × 1.0.
  So turning pays only when γ is above about 0.95. At γ = 0.8, declaring at once is best from almost every start.
- **That squeezes DQN from both sides.** At γ = 1 its values blow up (part 2), and γ = 0.99 only half fixed that (part 3). Anything below about 0.95 makes guessing the best policy. The usable range is narrow and sits close to 1, where DQN is least stable.
- **Why the paper didn't hit this.** Its agent never decides when it's done: the episode ends by itself when the head faces the talker, and every move earns a small reward or penalty. Its directions are also coarser (15°) and cover only the front half. Our agent must choose to declare and is scored only on that choice, which is the part a DQN finds hard here. We kept our task as it is.

| Agent | Runs | Final completion (360k–400k) | Actions ÷ oracle at the end | Mean return at the end | Wall time per run |
|---|---|---|---|---|---|
| SARSA, E1 α0 0.01, ε0 0.1 | 30 | 0.772 [0.689–0.831] | 1.51 | 969 | 2 min |
| DQN 2×64, every 4, γ 0.8 | 3 | 0.025 [0.024–0.025] | 0.09 (one action) | about 500 | under 1 min |

The γ = 0.8 runs are the purple line in the figure in part 2. Their wall times ran with only 3 runs at once.

## For the report: challenges of extending DQN to our framing (draft)

A few sentences for the report, if the team wants them. They aren't in `report/`; adding them there is the team's call.

> We also tried a deep Q-network (DQN; Mnih et al., 2015) over the same history features as SARSA, and it did not learn a useful policy. With γ = 1, as for SARSA, its value estimates diverged, since bootstrapped overestimates compound when nothing is discounted, and the greedy policy never declared. Discounting creates a dilemma specific to our framing: because the declaration reward falls linearly with angular error and directions are 9° apart, for any γ below about 0.95 an agent one step from the source earns more by declaring where it is than by turning onto it. At γ = 0.8, as in a related DQN head-orientation study (Ledder et al., arXiv:2409.10048), our DQN learned exactly that: it declared on its first action, at chance-level completion (2.5%). At γ = 0.99, values stayed bounded in two of three runs, but completion peaked at 13%, against 77% for SARSA. That study's agent did not face this trade-off: its episodes ended automatically on reaching the target, and every move earned a shaped reward. Ours must decide for itself when it has found the source, and that decision is what a DQN found hard to learn.
