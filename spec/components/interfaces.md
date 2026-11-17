# Shared interfaces

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §3.4 (R1–R5), §4.1, §4.4, §4.5, §4.6, §4.8, §4.11, §5.

## What this file is for

The system is built in pieces by separate coding agents: a table builder, an environment, learning agents, and an evaluation harness. This file fixes the handful of formats those pieces pass to each other, so that each piece can be built and tested on its own and still fit the others.

It holds formats only. Values such as the room size, the reward, and the noise level live in `spec.md`, and where an example here shows a value, `spec.md` wins.

Anything marked **New** was first written down here and especially needs review.

## 1. Code layout

| Item | Choice | Notes |
|---|---|---|
| Package | `soundloc/` | **New.** A new package beside the old `sim/` code. What happens to `sim/` is OQ12. |
| Python | 3.11 or later | **New.** Needed for the built-in TOML reader. `pyproject.toml` currently says 3.9. |
| Tests | `tests/`, run with pytest | Each acceptance test in spec.md §6 maps to at least one test function whose name contains its ID, e.g. `test_at1_...`. |

| Module | Holds | Component file |
|---|---|---|
| `soundloc/grid.py` | Angle and grid-index helpers | [grid_and_seeding.md](grid_and_seeding.md) |
| `soundloc/seeding.py` | Random streams for environment and agents | [grid_and_seeding.md](grid_and_seeding.md) |
| `soundloc/itd.py` | The one ITD function (§4.11) | [acoustic_table.md](acoustic_table.md) |
| `soundloc/table_builder.py` | Builds a lookup table from a table config | [acoustic_table.md](acoustic_table.md) |
| `soundloc/table.py` | Loads a table file and checks it against §3 below | [acoustic_table.md](acoustic_table.md) |
| `soundloc/config.py` | Loads and validates configs (§2 below) | This file |
| `soundloc/env.py` | Episode rules, rewards, and the formula front end | [environment.md](environment.md) |
| Agents, harness | Not specified yet | Later component files |

## 2. Configs

R1 says a run is fully described by its config. There are two kinds, both TOML files (**New**).

- A **table config** describes one lookup table: a room, a sound, and a receiver. It is all the table builder needs.
- A **run config** describes one training or evaluation run. It names the tables to use and never repeats what is in them.

Rules for both:

- Names carry units and angles are in degrees or grid indices (§5).
- An unknown key is an error. A missing key with no default is an error. Nothing is silently ignored.
- The loader returns a frozen (read-only) object. Each run writes the fully resolved config it used into its output folder.

### Table config

```toml
table_id = "r0__white50__points"     # used as the file name; letters, digits, _ only

[room]
size_m = [6.0, 5.0, 3.0]
rt60_target_s = 0.4                  # 0 means no reflections (max_order = 0)
head_position_m = [2.6, 2.2, 1.2]

[receiver]
kind = "point_mics"                  # "kemar" is the optional head (§4.12, OQ21)
mic_spacing_m = 0.18

[source]
distance_m = 1.75
signal = "white_noise"
burst_ms = 50
mic_snr_db = "none"                  # or a number

[grid]
n_directions = 40

[estimator]
window_ms = 100                      # analysis window, measured from when the burst is emitted
max_lag_us = "b_over_c"              # or a number, e.g. 1000 for the head
upsample = 16

[build]
fs_hz = 48000
speed_of_sound_m_s = 343.0
readings_per_cell = 200
seed = 138
```

### Run config

Only the parts needed by the pieces specified so far are fixed here. The `[agent]` and `[training]` sections will be defined in the agents and harness component files.

```toml
seed = 7                             # training episodes and the agent's own randomness
eval_seed = 20261116                 # validation and final-evaluation episodes

[tables]
train = "r0__white50__points"
eval = ["r0__white50__points"]       # plus the held-out rooms (OQ5)

[env]
sigma_us = 20.0
step_limit = 50
declare_scale = 1000.0
step_cost = 1.0
train_start_rule = "uniform"
```

**New, for review: `eval_seed` is separate from `seed`.** Every run in the project would use the same `eval_seed`, so every agent and every training seed is scored on exactly the same evaluation episodes. Differences between runs then come only from training. R3 and R5 require identical evaluation episodes across agents on one seed. This goes one step further and makes them identical across seeds too.

## 3. Lookup table file

One table is one NumPy `.npz` file named `<table_id>.npz`. It must load with `allow_pickle=False`.

| Entry | Type and shape | Meaning |
|---|---|---|
| `itd_us` | float32, `(n_directions, n_directions, readings_per_cell)` | Indexed `[heading_idx][source_idx][k]` (§4.4). ITD in µs with the §4.1 sign: a source on the left is positive. |
| `meta_json` | one UTF-8 string | A JSON object, described below. |

`meta_json` must contain:

| Key | Content |
|---|---|
| `schema_version` | `1` |
| `table_id` | As in the config |
| `config` | The fully resolved table config, as a nested object |
| `rt60_measured_s` | The reverberation time measured from the simulated room (§4.2), or `null` when there are no reflections |
| `max_lag_us` | The lag limit actually used, as a number |
| `versions` | Versions of Python, numpy, scipy, and pyroomacoustics used for the build |
| `created_utc` | Build time. The only entry allowed to differ between two builds of the same config. |

**Where tables live (New).** Tables are built into `.cache/tables/`, which git already ignores. They are not committed. Each run records the SHA-256 of every table file it used, so two runs can be checked to have used identical tables. Whether simulated tables are bit-identical across different laptops is untested. If they are not, the team should build each table once and share the file.

## 4. Environment interface

Only the shape of the interface is fixed here. The episode rules are in spec.md §4.5 and §4.6 and are spelled out in [environment.md](environment.md).

**Action codes.** These match the homework environment (OQ20).

| Code | Action | Effect on `heading_idx` |
|---|---|---|
| 0 | Turn left | +1, wrapping at `n_directions` |
| 1 | Turn right | −1, wrapping |
| 2 | Listen | None |
| 3 | Declare | None. Ends the episode. |

**Calls.**

```python
obs_us = env.reset(split, episode_idx)            # the initial reading (§4.5)
obs_us, reward, done = env.step(action)           # obs_us is None when done
hidden = env.hidden_state()                       # for logging only (R4)
```

- `split` is `"train"`, `"val"`, or `"test"`. `"test"` is the final evaluation (§4.8).
- `obs_us` is one float, o_t in µs (§4.4). The agent is given `obs_us`, `reward`, and `done`, and nothing else.
- `hidden_state()` returns `heading_idx`, `source_idx`, and the raw table reading r_t before noise. Only the harness may call it. Agents never receive it (§4.4).
- **New:** the interface does not use the Gymnasium library. It is small enough not to need the dependency.

**Acoustic front end (§4.11).** The environment gets raw readings through one call, so a table, hardware, or (if OQ20 allows) the formula can stand behind it:

```python
reading_us = front_end.reading_us(heading_idx, source_idx, u)
```

`u` is a float in [0, 1) supplied by the environment (see [grid_and_seeding.md](grid_and_seeding.md) §2). The table front end returns `itd_us[heading_idx][source_idx][floor(u * K)]`. A hardware front end ignores `u`. The environment, not the front end, adds the internal noise ε_t.

## 5. Output files

**Run folder (New).** Each run writes to `runs/<run_id>/`:

| File | Content |
|---|---|
| `config.toml` | The fully resolved run config |
| `tables.json` | `table_id` and SHA-256 for every table used |
| `train_summary.npz` | One row per training episode (below) |
| `eval/<split>__<table_id>__<n>.npz` | One file per evaluation pass, where `<n>` is the number of training episodes completed (below) |
| Saved policies (R2) | Format to be set in the agents component file |

**Evaluation file.** Full trajectories (R4). Arrays have one row per episode. Per-step arrays have `step_limit + 1` columns: column 0 is the state at the start, and column t is the state after action t. Unused columns are filled with −1 for integers and NaN for floats.

| Entry | Type and shape | Meaning |
|---|---|---|
| `episode_idx` | int32 `(E,)` | |
| `source_idx` | int8 `(E,)` | Hidden. Fixed within an episode. |
| `heading_idx` | int8 `(E, T+1)` | Hidden. |
| `reading_us` | float32 `(E, T+1)` | Hidden. The raw table reading r_t. |
| `obs_us` | float32 `(E, T+1)` | What the agent saw, o_t. |
| `action` | int8 `(E, T+1)` | Column 0 is −1. |
| `n_actions` | int8 `(E,)` | Actions taken, including declare |
| `declared` | bool `(E,)` | False means the step limit was reached |
| `error_steps` | int8 `(E,)` | Grid steps between the source and the declared heading, the short way round. −1 if not declared. |
| `episode_return` | float32 `(E,)` | |

**Training summary (New, for review).** `n_actions`, `declared`, `error_steps`, and `episode_return` for every training episode, with no per-step data. R4 asks for every episode's full trajectory. Keeping full trajectories only for evaluation episodes is a proposed narrowing: H2 and the strategy analysis use evaluation episodes, and full training trajectories for every run would be large.

## Acceptance tests

### AT14. Configs are validated
- **Covers:** `soundloc/config.py`
- **Pass:**
  1. The example table config and run config above load without error.
  2. Adding an unknown key to either raises an error that names the key.
  3. Removing a required key raises an error that names the key.
  4. The loaded object cannot be modified.

## Out of scope for this file

- Episode logic, reward calculation, and start-state rules ([environment.md](environment.md) and [grid_and_seeding.md](grid_and_seeding.md)).
- Agent state, algorithms, saved-policy format (agents component file, after OQ2 and OQ3).
- Training loop, validation schedule, plots (harness and analysis component files, later).
