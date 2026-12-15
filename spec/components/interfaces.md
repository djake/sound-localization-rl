# Shared interfaces

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §3.4 (R1–R5), §4.1, §4.2, §4.4–§4.6, §4.8, §4.11, §4.12, §5.

## What this file is for

The system is built in pieces by separate coding agents: a table builder, an environment, learning agents, and an evaluation harness. This file fixes the handful of formats those pieces pass to each other, so that each piece can be built and tested on its own and still fit the others.

It holds formats only. Values such as the rooms, the reward, and the noise level live in `spec.md`, and where an example here shows a value, `spec.md` wins.

Anything marked **New** was first written down here and especially needs review.

## 1. Code layout

| Item | Choice | Notes |
|---|---|---|
| Package | `soundloc/` | **New.** Replaces the old `sim/` code, which was deleted (D46). |
| Python | 3.12 or later | Needed for the built-in TOML reader and the `type` statement. |
| Pinned versions | Every package, through `uv.lock`; pyroomacoustics 0.10.1 in the `acoustics` extra | The seeding recipe needs a fixed numpy. pyroomacoustics is needed only for the AT5 check, through the spike's estimator ([acoustic_table.md](acoustic_table.md) §3). |
| Tests | `tests/`, run with pytest | Each acceptance test maps to at least one test function whose name contains its ID, e.g. `test_at1_...`. Tests that build tables or train for minutes carry `@pytest.mark.slow`; CI runs the rest ([tasks.md](../tasks.md)). |

| Module | Holds | Component file |
|---|---|---|
| `soundloc/grid.py` | Angle and grid-index helpers | [grid_and_seeding.md](grid_and_seeding.md) |
| `soundloc/seeding.py` | Random streams for environment and agents | [grid_and_seeding.md](grid_and_seeding.md) |
| `soundloc/table.py` | Loads a table file and checks it against §3 below | [acoustic_table.md](acoustic_table.md) |
| `soundloc/config.py` | Loads and validates configs (§2 below) | This file |
| `soundloc/environment.py` | The protocols and shared types: `Environment`, `AcousticFrontEnd`, `Action`, `Split`, `HiddenState`, `Reading` | This file, §4 |
| `soundloc/sound_environment.py` | Episode rules, rewards, and the formula front end: `SoundEnvironment` | [environment.md](environment.md) |
| `soundloc/agents/`, `soundloc/harness/`, `soundloc/analysis/` | Agents and baselines, runs and evaluation, figures | [learning_agents.md](learning_agents.md), [harness.md](harness.md), [analysis.md](analysis.md) |

**Argument order (New).** Any function that takes both a heading index and a source index takes them as keyword-only arguments (`heading_idx=`, `source_idx=`). Positional order is too easy to swap, and AT4 would not catch a swap.

## 2. Configs

R1 says a run is fully described by its config. A **run config** is a TOML file (**New**). It names the tables to use and never repeats what is in them.

A **table description** records how one table was made: room, sound, receiver, and estimators. The tables come from the spikes rather than being built (D50, D55), so this is not a config anyone loads. Each table records it in its `meta_json` as `config`, in the shape below.

Rules for the run config:

- Names carry units and angles are in degrees or grid indices (§5).
- An unknown key is an error. A missing key with no default is an error. Nothing is silently ignored.
- Numbers may be written as integers or floats. Keys that take a number or a special string (`mic_snr_db = "none"`) accept exactly those.
- The loader returns a frozen (read-only) object. Each run writes the fully resolved config it used into its output folder.

### Table description (recorded in each table)

```toml
table_id = "t4__white50__kemar"      # used as the file name; letters, digits, _ only

[room]
size_m = [6.0, 5.0, 3.0]
head_position_m = [2.6, 2.2, 1.2]
max_order = 30                       # reflection order cap for the 100 ms shortcut; 0 means echo-free
# Exactly one of the two absorption descriptions:
# rt60_target_s = 0.4                # a single absorption value from inverse_sabine
[room.materials]                     # pyroomacoustics named materials
floor = "carpet_thin"
ceiling = "felt_5mm"
west = "smooth_brickwork_10mm_pointing"
east = "smooth_brickwork_10mm_pointing"
south = "chairs_unoccupied_plastic"
north = "smooth_brickwork_10mm_pointing"

[receiver]
kind = "kemar"

[source]
distance_m = 1.75
signal = "white_noise"
burst_ms = 50
mic_snr_db = "none"                  # or a number

[grid]
n_directions = 40

[estimator]
onset_threshold = 0.10               # fraction of the maximum combined level
onset_rms_ms = 0.5
onset_backoff_ms = 0.5
itd_window_ms = 5
itd_taper = "hann"
itd_band_hz = [200, 8000]
max_lag_us = 1000
upsample = 16
ild_window_ms = 50
ild_taper = "rect"

[build]
fs_hz = 48000
speed_of_sound_m_s = 343.0
readings_per_cell = 200
seed = 138
```

An echo-free table has `max_order = 0` and no absorption description.

### Run config

The `[agent]` and `[training]` sections will be defined in the agents and harness component files. R1 cannot be met until they are.

```toml
seed = 7                             # training episodes and the agent's own randomness
eval_seed = 20261116                 # validation and final-evaluation episodes

[tables]
train = ["t1__white50__kemar", "t2__white50__kemar", "t3__white50__kemar", "t4__white50__kemar"]
eval = ["t1__white50__kemar", "t2__white50__kemar", "t3__white50__kemar", "t4__white50__kemar"]   # D57: training rooms only

[env]
sigma_us = 80.0                      # the experiments' fixed noise level (spec §4.4)
ild_noise_ratio_db_per_us = 0.025    # rho in spec.md §4.4, derived by rule and recorded here
ild_edge_db = 1.0                    # e in spec.md §4.4, derived by rule and recorded here
step_limit = 50
declare_scale = 1000.0
partial_credit = true
step_cost = 1.0
train_start_rule = "uniform"
```

The order of `tables.train` fixes the room numbers used by the seeding recipe ([grid_and_seeding.md](grid_and_seeding.md)).

**`eval_seed` is separate from `seed`.** Every run in the project uses the same `eval_seed`, so every agent and every training seed is scored on exactly the same evaluation episodes. Differences between runs then come only from training.

## 3. Lookup table file

One table is one NumPy `.npz` file named `<table_id>.npz`. It must load with `allow_pickle=False`.

| Entry | Type and shape | Meaning |
|---|---|---|
| `itd_us` | float32, `(n_directions, n_directions, readings_per_cell)` | Indexed `[heading_idx][source_idx][k]` (§4.4). ITD in µs; a source on the left is positive. |
| `ild_db` | float32, same shape and index | ILD in dB from the same burst k; a source on the left is positive. |
| `meta_json` | one UTF-8 string | A JSON object, described below. |

`meta_json` must contain:

| Key | Content |
|---|---|
| `schema_version` | `2` |
| `table_id` | The table's name, e.g. `t4__white50__kemar` |
| `config` | The table description (§2), as a nested object |
| `estimators` | A text description of the onset rule and both estimators (window, taper, band, energy weighting) |
| `rt60_measured_s` | The mean of the 500 Hz–4 kHz octave-band T30 values (§4.2), or `null` when there are no reflections |
| `rt60_by_octave_s` | Each octave's T30, or `null` |
| `max_lag_us` | The lag limit actually used, as a number |
| `versions` | Package versions recorded by the spike that built it, where available |
| `source` | For each spike file the table came from: its path and SHA-256 |
| `created_utc` | When the table was exported in this format |

**Where tables live (D55).** The nine tables are committed in `spikes/shared_tables/tables/`, about 2.6 MB each. Each run records the SHA-256 of every table file it used, so two runs can be checked to have used identical tables.

## 4. Environment interface

The episode rules are in spec.md §4.5 and §4.6 and are spelled out in [environment.md](environment.md). The interface is written as two `typing.Protocol` classes in `soundloc/environment.py`, `Environment` and `AcousticFrontEnd`, with the action codes as the `Action` enum and the splits as the `Split` enum.

**Action codes.**

| Code | Action | Effect on `heading_idx` |
|---|---|---|
| 0 | Turn left | +1, wrapping at `n_directions` |
| 1 | Turn right | −1, wrapping |
| 2 | Listen | None |
| 3 | Declare | None. Ends the episode. |

**Calls.**

```python
reading = sound_environment.reset(split, episode_idx, room=None)    # the initial reading (§4.5); room only for "test"
reading, reward, is_terminal = sound_environment.step(action)       # reading is None once the episode is over
hidden_state = sound_environment.hidden_state()                     # for logging only (R4)
```

- `split` is `"train"`, `"val"`, or `"test"`. `"test"` is the final evaluation (§4.8), run once per room with the room named.
- `reading` is a tuple `(itd_us, ild_db)` of two floats (§5). The agent is given `reading`, `reward`, and `is_terminal`, and nothing else.
- `hidden_state()` returns `room`, `heading_idx`, `source_idx`, the last raw reading pair r_t actually taken, and t. Only the harness may call it.
- The interface does not use the Gymnasium library.

**Acoustic front end (§4.11).** The environment gets raw readings through one call per room:

```python
itd_us, ild_db = front_end.reading(heading_idx=h, source_idx=s, burst_choice=b)
```

`burst_choice` is a float in [0, 1) supplied by the environment (the draw `u` in the seeding recipe). The table front end returns entry `floor(burst_choice * K)` of both `itd_us` and `ild_db` for the cell, so both cues come from the same burst. The environment, not the front end, adds the internal noise.

## 5. Output files

**Run folder (New).** Each run writes to `runs/<run_id>/`:

| File | Content |
|---|---|
| `config.json` | The fully resolved run config (`Experiment.run_config`): agent, environment, and testbed settings, defaults included |
| `tables.json` | `table_id` and SHA-256 for every table used |
| `train_summary.npz` | One row per training episode (below) |
| `eval/val__<n>.npz` | One file per validation pass, where `<n>` is the number of training episodes completed |
| `eval/test__<table_id>.npz` | One file per room for the final evaluation |
| Saved policies (R2) | Format to be set in the agents component file. Q tables are saved at full precision; the pilots' rounded tables shifted one seed's re-scored return by 8.6 points. |

**Evaluation file (D49).** Two parts. Every episode gets a summary row. Only a subset gets a full trajectory: none in validation files, and episodes 0 … `test_episodes_logged_step_by_step` − 1 in test files (1,000 per room, which is 25 balanced blocks of 40). Saving every trajectory would have needed about 250 GB across the experiments.

*Episode summaries,* one row per episode:

| Entry | Type and shape | Meaning |
|---|---|---|
| `episode_idx` | int32 `(E,)` | |
| `room` | int8 `(E,)` | Index into the run's table list. Hidden. |
| `start_dir` | int8 `(E,)` | Starting direction, source relative to the nose, 0 … 39. Hidden. |
| `first_obs_itd_us`, `first_obs_ild_db` | float32 `(E,)` | The initial observation |
| `n_actions`, `n_turns`, `n_listens` | int8 `(E,)` | Actions taken in total, including declare; turns; listens |
| `turned_before_declare` | bool `(E,)` | At least one turn before declaring (false if not declared) |
| `declared` | bool `(E,)` | False means the step limit was reached |
| `error_steps` | int8 `(E,)` | Grid steps between the source and the declared heading, the short way round. −1 if not declared. |
| `episode_return`, `oracle_return` | float32 `(E,)` | |

*Trajectories,* one row per episode in the subset (`traj_episode_idx` gives which). Per-step arrays have `step_limit + 1` columns: column 0 is the state at the start, and column t is the state after action t. Unused columns are −1 for integers and NaN for floats.

| Entry | Type and shape | Meaning |
|---|---|---|
| `traj_episode_idx` | int32 `(S,)` | |
| `heading_idx` | int8 `(S, T+1)` | Hidden. |
| `reading_itd_us`, `reading_ild_db` | float32 `(S, T+1)` | Hidden. The raw table reading r_t. |
| `obs_itd_us`, `obs_ild_db` | float32 `(S, T+1)` | What the agent saw, o_t. |
| `action` | int8 `(S, T+1)` | Column 0 is −1. |

**Training summary.** `room`, `n_actions`, `declared`, `error_steps`, and `episode_return` for every training episode, with no per-step data. Together with the evaluation format above, this narrows R4 (spec §3.4).

## Acceptance tests

### AT14. Configs are validated
- **Covers:** `soundloc/config.py`
- **Pass:**
  1. The example run config loads without error.
  2. Adding an unknown key raises an error that names the key.
  3. Removing a required key raises an error that names the key.
  4. The loaded object cannot be modified.

## Out of scope for this file

- Episode logic, reward calculation, and start-state rules ([environment.md](environment.md) and [grid_and_seeding.md](grid_and_seeding.md)).
- Agent state, saved-policy format (agents component file).
- Training loop, validation schedule, plots (harness and analysis component files, later).
