# Component: harness and evaluation

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §3.1 (E1), §3.4 (R1–R5), §4.6, §4.8, §4.10, and the component files [interfaces.md](interfaces.md), [environment.md](environment.md), and [learning_agents.md](learning_agents.md).

## What this component is for

The harness runs experiments. It trains an agent from a run config, checks it on validation episodes as it learns, keeps the best version, scores that version on every room's test episodes, and writes everything to disk. It also runs whole experiments (many runs across seeds and settings) and computes the summary numbers the report needs.

It knows agents only through the interface in [learning_agents.md](learning_agents.md) §2, so it trains the learning agents and the hand-written rules the same way.

Anything marked **New** was first written down here and especially needs review.

## 1. Code layout

| Module | Holds |
|---|---|
| `soundloc/harness/experiment.py` | `Experiment` and `Testbed`: an experiment's agent hyperparameters (the agent spec), environment config (`SoundEnvironmentSpec`), and testbed config, in one frozen dataclass. Replaces the TOML run config (D61). |
| `soundloc/harness/episode.py` | `run_episode`: one episode, with full trajectory logging (R4), and `write_episode_logs` for the evaluation file |
| `soundloc/harness/train.py` | `do_run(experiment, run_idx, runs_dir=...)`: one run, from training through the test passes, into `runs/<experiment>/run_<NN>/` |
| `soundloc/harness/metrics.py` | Metrics from evaluation files (§4) |
| `soundloc/harness/experiments.py` | `do_experiments(experiments, workers=..., runs_dir=...)` (both required): every run of every experiment, in parallel, skipping finished runs (§5) |
| `soundloc/experiments/<name>.py` | One module per experiment, listing its `Experiment`s. Command: `uv run python -m soundloc.experiments.e1 --workers 8` |
| `soundloc/harness/stats.py` | Summaries across runs and confidence intervals (§6), learning curves, failed runs, and the choice of the setting shown alone |

## 2. One run (`train.py`)

1. **Set up.** Write the run's resolved config (`Experiment.run_config(run_idx=..., seed=...)`, every setting) to `config.json`. Load every table it names and record their SHA-256 in `tables.json`. Build the environment and the agent (the agent spec's `build(seed=...)`, which uses `agent_rng(seed)`).
2. **Train.** For training episode i = 0 … N − 1: `run_episode(env, agent, "train", i, greedy=False)`. Append one row to the training summary ([interfaces.md](interfaces.md) §5).
3. **Validate** before the first training episode, then after every 5,000 training episodes (§4.8, D53). A validation pass is 1,120 greedy episodes on the `"val"` split, one room per block of 40. Write `eval/val__<n>.npz` with **episode summaries only** ([interfaces.md](interfaces.md) §5). For learners, save the policy each time it gives the best mean validation return so far, as `policy_best.npz`. Ties go to the earlier checkpoint (**New**).
4. **Finish training.** Save `policy_final.npz`.
5. **Test.** Load `policy_best.npz`. For every room in `tables.eval`, run 20,000 greedy episodes on the `"test"` split with that room named (D53), and write `eval/test__<table_id>.npz`: episode summaries for all 20,000, and full trajectories for episodes 0–999 only (25 balanced blocks of 40). Every room uses the same episodes, so differences between rooms are paired. Runs with `training.test = false` skip this step; E4 does, because only validation feeds its choice.
6. **Summarize.** Write `summary.json`: the metrics of §4 for each test room, for every test room together (`test_all_rooms`: the room files joined with `pool_evaluations`, so each test episode counts once), and for each validation pass, plus wall time and steps per second.

**Hand-written rules and the random agent** skip steps 2–4. They have nothing to learn, so they get the test passes only.

**Test episodes never inform a choice.** Checkpoint choice (step 3) and the choice of the setting shown alone (§5) read validation results only. Validation is shared by every run, so a score chosen on it is optimistic; the reported number comes from test (§4.8).

**Training length** and the evaluation sizes come from the experiment's `Testbed` (**New**):

```python
Testbed(
    training_episodes=400_000,
    validate_every=5_000,
    validation_episodes=1_120,
    test_episodes_per_room=20_000,
    test_episodes_logged_step_by_step=1_000,   # test episodes kept with full trajectories, per room
    run_test=True,               # False skips step 5
)
```

**Measured cost.** One full E1 run takes about 42 s on the laptop and writes about 12 MB.

## 3. One episode (`episode.py`)

```python
traj = run_episode(env, agent, split, episode_idx, greedy, room=None)
```

It drives the loop in [learning_agents.md](learning_agents.md) §2. For evaluation episodes it records the episode summary, and for the trajectory subset the full trajectory, in the format of [interfaces.md](interfaces.md) §5, taking the hidden values from `env.hidden_state()` after each step. Agents never see them. For training episodes it records only the summary row.

It also records each evaluation episode's **oracle return**, 1000 − (d + 1) where d is the starting `error_steps` (§4.6). This is how the oracle is "run" without being an agent.

## 4. Metrics (`metrics.py`)

Computed from one evaluation file, overall and per room (`compute_metrics`). "Within 18°" means starting directions within 2 grid steps of 0 or of 20. A first ITD reading counts as "centered" within ±40 µs, the spec's edge, whatever edges the agent uses (**New**). `summary.json` holds every metric for each test room and for every test room together, and completion, actions relative to the oracle, and mean return for each validation pass.

| Metric | Definition | Used for |
|---|---|---|
| Completion | Share of episodes declared while facing the source exactly (`error_steps` = 0) | Primary |
| Actions relative to the oracle | Mean actions per episode ÷ mean oracle actions (d + 1) on the same episodes. A timeout counts as its 50 actions. | Primary (D58) |
| Return | Mean episode return, with its standard error | Choosing checkpoints and settings; secondary |
| Fraction of oracle | Mean return ÷ mean oracle return on the same episodes | Secondary |
| Timeout rate | Share of episodes that reached the step limit | Reported on its own |
| Steps before declaring | Mean actions in declared episodes | Secondary |
| Listening | Listens per episode, and the share of actions that are listens | Secondary |
| Angular error | Mean error at declaration, in degrees | Secondary |
| By starting direction | Completion, listens, and turns for each of the 40 starting directions | Front–back failures |
| Front/back measures | For starts within 18° of dead ahead and of dead behind: completion, and the share of declared episodes that turned at least once before declaring. The same share for episodes whose first ITD reading was centered. | Descriptive; ties the results to the literature on front/back confusion (D60) |
| By room | Return and completion per room | Room comparison (spec §4.8) |

**Learning curves** are the validation completion, actions relative to the oracle, and return against training episodes, per run. Experiments summarize them across runs (§6).

**A failed run** is a run whose test timeout rate is above 5% in any training room (**New**). Failed runs are listed in the experiment summary and kept in every statistic, not dropped (§4.10).

## 5. Experiments (`experiments.py`)

An experiment module lists its `Experiment`s in Python (D61), e.g. `soundloc/experiments/e1.py`:

```python
E1 = [
    Experiment(
        name=f"E1_alpha{alpha}_epsilon{epsilon}",
        agent=SarsaSpec(TabularAgentSettings(alpha_start=alpha, epsilon_start=epsilon)),
    )
    for alpha in (0.01, 0.1)
    for epsilon in (0.1, 0.3)
]
```

Each `Experiment` is one setting, run `n_runs` times (30 in E1). The runs are independent repeats; run i is seeded with i so that it can be reproduced. The config classes (`Experiment`, `Testbed`, `SoundEnvironmentSpec`, `SoundEnvironmentSettings`, `TabularAgentSettings`) have no defaults, so an experiment module writes out every value, and reads as the complete list of settings (D61). In practice `e1.py` spells out the environment and testbed once each and every agent hyperparameter for each of its four settings.

- Each run is one process using one core and little memory, so runs can be spread over as many workers as the machine has cores. The number of workers is given when the experiment is started, never written into the code. Results do not depend on the number of workers or on the order runs finish.
- A run whose folder already holds a complete `summary.json` is skipped, so an interrupted experiment resumes where it stopped. A run folder without one is deleted and the run started again.
- Each experiment writes `runs/<name>/summary.json` (§6) next to its runs' folders, `runs/<name>/run_NN/`, each of which holds its own `config.json`.
- **What is committed (D61).** Each run's `config.json`, `tables.json`, `summary.json` and policies, and each experiment's `summary.json`: every number the report uses, about 14 MB for E1. The evaluation files and `train_summary.npz` (about 1.4 GB for E1) stay local, except the one test file F12 draws its example episodes from.

**The core experiments.**

| Experiment | Runs | Notes |
|---|---|---|
| E1 | SARSA, 4 settings (learning rate {0.01, 0.1} × ε {0.1, 0.3}) × 30 runs = 120, at σ_ITD = 80 µs. Runs 0–29, each seeded with its index. | Test passes on T1–T4. |
| E6 | SARSA at E1's α₀ = 0.01, ε₀ = 0.1 with other ITD and ILD bins at 3 settings × 30 runs = 90, with E1's environment, testbed and run seeds (D63). | Test passes on T1–T4. Not used to choose the setting shown alone. |
| E7 | E6's two evenly spaced settings × 30 runs = 60, with 1,200,000 training episodes (D64). | Test passes on T1–T4. Not used to choose the setting shown alone. |
| E8 | E6's evenly spaced 5 / 3 bins with `partial_credit` off × 30 runs (D65). | Test passes on T1–T4. Not used to choose the setting shown alone. |
| E10 | Deep Sarsa at 3 settings × 3 runs = 9, with E8's environment and run seeds (D67). | No test passes: it only chooses a deep Sarsa setting, on validation. |
| E11 | Deep Sarsa, E10's chosen setting × 30 runs, with E8's environment, testbed and run seeds (D68). | Test passes on T1–T4, for the best checkpoint and for the final policy (§6). |
| E12 | Tabular SARSA with E1's bins and E8's reward × 30 runs (D70). | Test passes on T1–T4. Not used to choose the setting shown alone. |
| E13 | Deep Sarsa with a lower final learning rate × 10 runs, with E11's environment and run seeds (D71). | No test passes: judged on the last validation passes. |
| Baselines | 4 rules, one run each; the random agent with 30 runs | Scored on the same test episodes as the agents |

**The setting shown alone.** Figures that show one agent (by direction, by room, example trajectories) use the E1 setting with the highest median validation return at the chosen checkpoints. Ties go to the smaller learning rate, then the smaller ε: `choose_setting` picks the first listed among ties, and E1 is listed in that order. The experiment summary records the choice, and it reads validation results only (each run's validation return at its chosen checkpoint, from its `summary.json`). Every setting still appears in the main results.

**Cost (estimate).** About 25 s of training per run (Head+ILD pilot), plus 80 validation passes and test passes of 4 rooms × 20,000 episodes. Roughly 1–2 core-hours for E1 and the baselines: about 15–25 min on 8 workers. The laptop's extra cores are slower efficiency cores, so 8 workers is not 8× one.

**Disk (estimate).** About 7 MB per run with test passes on 4 rooms, so roughly 1 GB for E1. Saving every test episode's full trajectory would have needed about 250 GB (D49).

## 6. Statistics (`stats.py`)

- **Across runs,** each metric is reported as the median with minimum and maximum, and the mean with a 95% confidence interval from the t-distribution with n − 1 degrees of freedom.
- **Learning curves** are the median and interquartile range across runs at each validation point.
- **Paired comparisons** use the same test episodes. An agent against a rule is the per-run difference on those episodes. Two rooms are the per-run difference between their test returns. These are descriptive; there is no formal hypothesis test (D57).
- **Final policies** (`final_test.py`, D68). For E8 and E11, the policy each run ended with is also scored on the test episodes, from its saved `policy_final.npz`, and written to `final_test.json`. The best checkpoint shows how good an agent training found; the final policy shows whether training can be relied on to end with a good one.
- **Unseen rooms** (`soundloc/experiments/unseen_rooms.py`, D69). E8's and E11's best checkpoints and final policies are also scored on the test episodes in HO1–HO4, and written to `unseen_rooms.json`. These scores decide nothing.

The experiment summary writes every number the report quotes in one place, so each claim can be traced to a file.

## Acceptance tests

### AT27. Runs are repeatable
- **Covers:** `train.py`, `experiments.py`
- **Setup:** a short run (2,000 training episodes, validation every 500, test passes of 400 episodes) with a SARSA agent and the formula front end.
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
- **Pass:** on a small hand-built evaluation file with known answers, every metric in §4 matches to 1e-9, including the front/back measures and the by-direction breakdowns. On a real test file, completion by direction averaged over the 40 directions equals overall completion.

### AT30. Choices never read test results
- **Covers:** checkpoint choice and the choice of the setting shown alone (§5)
- **Pass:**
  1. Deleting every test file and re-running the choices gives the same checkpoint and the same setting.
  2. With two checkpoints tied on validation return, the earlier one is chosen.
  3. With two E1 settings tied, the one with the smaller learning rate is chosen.

### AT31. Retired
Retired with the room-effect test (D57). The ID is not reused.

## Out of scope

- The learning update rules ([learning_agents.md](learning_agents.md) §5).
- Plots and report tables (analysis component file, next).
- Building tables (`acoustic_table.md`).
