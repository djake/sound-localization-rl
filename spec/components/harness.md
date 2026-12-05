# Component: harness and evaluation

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §3.1 (E1–E4), §3.4 (R1–R5), §4.6, §4.8, §4.10, and the component files [interfaces.md](interfaces.md), [environment.md](environment.md), and [learning_agents.md](learning_agents.md).

## What this component is for

The harness runs experiments. It trains an agent from a run config, checks it on validation episodes as it learns, keeps the best version, scores that version on every room's test episodes, and writes everything to disk. It also runs whole experiments (many runs across seeds, noise levels, and settings) and computes the summary numbers the hypotheses need, including the room-effect test for H5.

It knows agents only through the interface in [learning_agents.md](learning_agents.md) §2, so it trains the learning agents and the hand-written rules the same way.

Anything marked **New** was first written down here and especially needs review.

## 1. Code layout

| Module | Holds |
|---|---|
| `soundloc/harness/episode.py` | `run_episode`: one episode, with full trajectory logging (R4) |
| `soundloc/harness/train.py` | One run: training, validation, checkpoint choice, test passes. Command: `python -m soundloc.harness.train <run_config.toml>` |
| `soundloc/harness/metrics.py` | Metrics from evaluation files (§4) |
| `soundloc/harness/experiments.py` | Many runs from an experiment file, in parallel (§5). Command: `python -m soundloc.harness.experiments <experiment.toml> --workers N` |
| `soundloc/harness/stats.py` | Seed summaries, confidence intervals, the room-effect test (§6) |

## 2. One run (`train.py`)

1. **Set up.** Load and validate the run config. Load every table it names and record their SHA-256 in `tables.json`. Build the environment and the agent (`make_agent`, with `agent_rng(seed)`). Write the resolved `config.toml`.
2. **Train.** For training episode i = 0 … N − 1: `run_episode(env, agent, "train", i, greedy=False)`. Append one row to the training summary ([interfaces.md](interfaces.md) §5).
3. **Validate** before the first training episode, then after every 5,000 training episodes (§4.8, D53). A validation pass is 1,120 greedy episodes on the `"val"` split, one room per block of 40. Write `eval/val__<n>.npz` with **episode summaries only** ([interfaces.md](interfaces.md) §5). For learners, save the policy each time it gives the best mean validation return so far, as `policy_best.npz`. Ties go to the earlier checkpoint (**New**).
4. **Finish training.** Save `policy_final.npz`.
5. **Test.** Load `policy_best.npz`. For every room in `tables.eval`, run 20,000 greedy episodes on the `"test"` split with that room named (D53), and write `eval/test__<table_id>.npz`: episode summaries for all 20,000, and full trajectories for episodes 0–999 only (25 balanced blocks of 40). Every room uses the same episodes, so differences between rooms are paired. Runs with `training.test = false` skip this step; E4 does, because only validation feeds its choice.
6. **Summarize.** Write `summary.json`: the metrics of §4 for each test room and each validation pass, plus wall time and steps per second.

**Hand-written rules and the random agent** skip steps 2–4. They have nothing to learn, so they get the test passes only.

**Test episodes never inform a choice.** Checkpoint choice (step 3) and the E4 setting choice (§5) read validation files only. Validation is shared by every run, so a score chosen on it is optimistic; the reported number comes from test (§4.8).

**Training length** comes from the `[training]` section (**New**):

```toml
[training]
episodes = 400000
test = true                 # false skips step 5 (E4)
trajectory_episodes = 1000  # test episodes kept with full trajectories, per room
```

## 3. One episode (`episode.py`)

```python
traj = run_episode(env, agent, split, episode_idx, greedy, room=None)
```

It drives the loop in [learning_agents.md](learning_agents.md) §2. For evaluation episodes it records the episode summary, and for the trajectory subset the full trajectory, in the format of [interfaces.md](interfaces.md) §5, taking the hidden values from `env.hidden_state()` after each step. Agents never see them. For training episodes it records only the summary row.

It also records each evaluation episode's **oracle return**, 1000 − (d + 1) where d is the starting `error_steps` (§4.6). This is how the oracle is "run" without being an agent.

## 4. Metrics (`metrics.py`)

Computed from one evaluation file, overall and per room. "Within 18°" means starting directions within 2 grid steps of 0 or of 20.

| Metric | Definition | Used for |
|---|---|---|
| Return | Mean episode return, with its standard error | All |
| Fraction of oracle | Mean return ÷ mean oracle return on the same episodes | Primary |
| Completion | Share of episodes declared within 1 step of the source | Primary |
| Timeout rate | Share of episodes that reached the step limit | Reported on its own |
| Steps before declaring | Mean actions in declared episodes | Secondary |
| Listening | Listens per episode, and the share of actions that are listens | H3 |
| Angular error | Mean error at declaration, in degrees | Secondary |
| By starting direction | Completion, listens, and turns for each of the 40 starting directions | Front–back failures |
| H2 measures | For starts within 18° of dead ahead and of dead behind: completion, and the share of declared episodes that turned at least once before declaring. The same share for episodes whose first ITD reading was centered. | H2 |
| By room | Return and completion per room | H4, H5 |

**Learning curves** are the validation returns against training episodes, per run. Experiments summarize them across seeds (§6).

**A failed seed** is a run whose test timeout rate is above 5% in any training room (**New**). Failed seeds are listed in the experiment summary and kept in every statistic, not dropped (§4.10).

## 5. Experiments (`experiments.py`)

An experiment file lists the runs as a product of settings over a base run config (**New**):

```toml
name = "E2_noise_sweep"
base = "configs/base_run.toml"
workers = 8

[vary]
"agent.kind" = ["q_learning", "sarsa"]
"env.sigma_us" = [10, 20, 40, 80, 160]
seed = { from = 0, count = 30 }
```

- Each run is one process using one core and little memory, so experiments use up to 8 workers on the laptop (D54). Results do not depend on the number of workers or on the order runs finish.
- A run whose folder already holds a complete `summary.json` is skipped, so an interrupted experiment resumes where it stopped.
- The experiment writes `experiments/<name>/index.json` (every run's settings and folder) and `experiments/<name>/summary.json` (§6).

**The core experiments.**

| Experiment | Runs | Notes |
|---|---|---|
| E4 grid | 16 settings × 2 algorithms × 8 seeds = 256, at σ_ITD = 20 µs, with `training.test = false`. Seeds 1000–1007. | Comes first. For each algorithm, the setting with the highest median validation return at the chosen checkpoint wins. Ties go to the smaller learning rate, then the smaller ε. The winning settings are written into the base run config for E1–E3. |
| E1 and E2 | 2 algorithms × 5 noise levels × 30 seeds = 300. Seeds 0–29. | E1 is the σ_ITD = 20 µs slice of E2, not separate runs. E4 uses different seeds, so the choice of settings does not reuse the seeds it is scored on. |
| E3 | No extra runs | The test passes already cover HO1–HO4 and the echo-free room. |
| Baselines | 4 rules × 5 noise levels, one run each; the random agent with 30 seeds | Scored on the same test episodes as the agents |

**The featured agent (D44).** After E2, the experiment summary records which algorithm is featured in the report: SARSA, unless Q-learning's median validation return at base noise (E2 at σ_ITD = 20 µs, chosen checkpoints) exceeds SARSA's by more than the larger of their interquartile ranges across seeds. It reads validation files only.

**Cost (estimate).** About 25 s of training per run (Head+ILD pilot), plus 80 validation passes and test passes of 9 rooms × 20,000 episodes. Roughly 4–5 core-hours for E1–E3 and the baselines, and about 2 for E4 without test passes: about 45–60 min and 15–30 min on 8 workers. The laptop's extra cores are slower efficiency cores, so 8 workers is not 8× one.

**Disk (estimate).** About 15 MB per run with test passes and 3 MB without, so roughly 6 GB for every experiment. Saving every test episode's full trajectory would have needed about 250 GB (D49).

## 6. Statistics (`stats.py`)

- **Across seeds,** each metric is reported as the median with minimum and maximum, and the mean with a 95% confidence interval from the t-distribution with n − 1 degrees of freedom.
- **Learning curves** are the median and interquartile range across seeds at each validation point.
- **Paired comparisons** use the same test episodes. An agent against a rule is the per-seed difference on those episodes. Two rooms are the per-seed difference between their test returns.

**The room-effect test for H5** (§4.8), fixed before the final runs:
1. Take the E2 runs at σ_ITD = 80 µs.
2. For each algorithm and each seed, compute g = mean test return in the echo-free room − mean test return in T4. Both are measured on the same 20,000 episodes.
3. Compute the mean of g over seeds and its 95% t-interval. The test requires at least 20 seeds; E2 has 30.
4. **H5 holds if the interval's lower end is above zero for both algorithms.** Report the intervals either way.
5. Alongside, report the Spearman rank correlation between each room's median test return and its measured RT60, over all nine rooms (echo-free counts as RT60 0).

The experiment summary writes the test's inputs and result in one place, so the claim in the report can be traced to a file.

## Acceptance tests

### AT27. Runs are repeatable
- **Covers:** `train.py`, `experiments.py`
- **Setup:** a short run (2,000 training episodes, validation every 500, test passes of 400 episodes) with a Q-learning agent and the formula front end.
- **Pass:**
  1. Running the same config twice gives byte-identical training summaries, evaluation files, and policies. Timing fields are excluded.
  2. An experiment of 4 such runs gives identical results with 1 worker and with 3.
  3. Killing an experiment mid-way and restarting it completes the missing runs and leaves the finished ones untouched.

### AT28. Evaluation logs are complete and consistent
- **Covers:** `episode.py`, the evaluation file format
- **Pass:** for every episode in a test file:
  1. For every episode with a full trajectory, replaying the logged actions in a fresh environment with the same split, episode number, and room reproduces the logged readings, observations, and return exactly.
  2. For every episode, the logged return equals the sum of the step costs plus the declaration reward computed from `error_steps`, and the summary agrees with the trajectory where both exist.
  3. The logged oracle return equals 1000 − (d + 1) for the logged start.
  4. Starting directions are balanced in every block of 40 (AT9).

### AT29. Metrics are computed correctly
- **Covers:** `metrics.py`
- **Pass:** on a small hand-built evaluation file with known answers, every metric in §4 matches to 1e-9, including the H2 measures and the by-direction breakdowns. On a real test file, completion by direction averaged over the 40 directions equals overall completion.

### AT30. Choices never read test results
- **Covers:** checkpoint choice and the E4 choice
- **Pass:**
  1. Deleting every test file and re-running the choices gives the same checkpoint and the same E4 setting.
  2. With two checkpoints tied on validation return, the earlier one is chosen.
  3. With two E4 settings tied, the one with the smaller learning rate is chosen.
  4. The featured-agent choice is the same with every test file deleted, and picks SARSA when the two algorithms' validation returns are equal.

### AT31. The room-effect test computes what §6 says
- **Covers:** `stats.py`
- **Pass:** on synthetic per-seed returns:
  1. Gaps drawn around +5 with SD 2 for 30 seeds, for both algorithms, give a passing test, with intervals matching a hand computation to 1e-9.
  2. The same with one algorithm's gaps centered on 0 gives a failing test.
  3. Fewer than 20 seeds raises an error rather than reporting a result.

## Out of scope

- The learning update rules ([learning_agents.md](learning_agents.md) §5).
- Plots and report tables (analysis component file, next).
- Building tables (`acoustic_table.md`).
