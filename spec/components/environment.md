# Component: environment

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §3.4 (R3–R5), §4.2, §4.4–§4.6, §4.8, §4.11, test AT3, and the component files [interfaces.md](interfaces.md) and [grid_and_seeding.md](grid_and_seeding.md).

**Module:** `soundloc/sound_environment.py`, implementing the `Environment` protocol in `soundloc/environment.py`. It uses numpy, `soundloc/grid.py`, and `soundloc/seeding.py`. It does not import pyroomacoustics.

## What this component is for

The environment runs one episode at a time. It keeps track of the room, where the head is pointing, and where the source is, hands the agent one reading pair (ITD, ILD) after each action, and works out the reward. It is the same for every agent, and it never tells the agent anything except the reading, the reward, and whether the episode is over.

It gets its raw readings from one acoustic front end per room ([interfaces.md](interfaces.md) §4), so the same environment runs on tables or on the formula front end.

Anything marked **New** was first written down here and especially needs review.

## 1. Construction

```python
sound_environment = SoundEnvironment(training_rooms, settings, seed, eval_seed, test_rooms=None, n_directions=40)
```

- `training_rooms` maps each training room's name to its front end, in the order of `tables.train` in the run config. The order fixes the room numbers. (A mapping rather than a list, so `hidden_state()` can report the room's name.)
- `test_rooms` maps a room name to a front end, for the `"test"` split. It is always given (no defaults, D61); E1 uses the training rooms.
- `settings` is a `SoundEnvironmentSettings`, made from the `[env]` section of the run config ([interfaces.md](interfaces.md) §2). The values are set in spec.md §4.4 and §4.6. The bin edges and `train_start_rule` belong to the run config but not to these settings: the environment doesn't use them.

| Setting | Meaning | Checked at construction |
|---|---|---|
| `sigma_us` | ITD noise σ_ITD (§4.4) | ≥ 0 |
| `ild_noise_ratio_db_per_us` | ρ, so σ_ILD = ρ · σ_ITD (§4.4) | ≥ 0 |
| ILD bin edges | In the agent's settings with the ITD edges ([learning_agents.md](learning_agents.md) §3); not used by the environment | > 0 |
| `step_limit` | Most actions in one episode (§4.6) | ≥ 1 |
| `declare_scale` | The reward for a perfect declaration (§4.6) | > 0 |
| `partial_credit` | Whether declaring at a wrong heading earns part of `declare_scale` (§4.6). True except in E8 (D65) | true or false |
| `step_cost` | The cost of each action (§4.6) | ≥ 0 |
| `train_start_rule` | How training episodes start. Only `"uniform"` is defined (§4.5). | |

**Building from a description.** `SoundEnvironmentSpec` (rooms by table id, settings, `eval_seed`) describes an environment completely except for the training seed, and `spec.build(seed)` returns a `SoundEnvironment` on the committed tables. It has no defaults: every value is written out where it is built. E1 (`soundloc/experiments/e1.py`) gives the spec's values: training and test rooms T1–T4 (D57), σ_ITD = 80 µs (D60), and `eval_seed` = 20261116.

## 2. Episode rules

### `reset(split, episode_idx, room=None)`

1. Get the episode's draws: `episode_draws(s, split, episode_idx, step_limit, n_rooms)`, where `s` is `seed` for `"train"` and `eval_seed` for `"val"` and `"test"`, and `n_rooms` is the number of training rooms.
2. Set the room by the rules in [grid_and_seeding.md](grid_and_seeding.md) §2: drawn for `"train"`, by block for `"val"`, and the named `room` for `"test"`. `room` must be given for `"test"` and must not be given otherwise (`ValueError`).
3. Set the starting heading and source from the draws, by the start rule in [grid_and_seeding.md](grid_and_seeding.md) §2.
4. Set the action count t to 0.
5. Take the initial reading (below) and return it.

**Test-only start (New).** `env._reset_to(heading_idx=…, source_idx=…, room=…, draws=…)` starts an episode in a chosen cell with given draws. Only tests may call it; it lets AT15 and AT16 reach every cell without searching episode numbers.

### `step(action)`

1. The action must be a Python `int` or a numpy integer with value 0, 1, 2, or 3. Anything else, including `True` and `1.0`, raises `ValueError`. A call after the episode has ended, or before the first `reset`, raises `RuntimeError`.
2. Add 1 to t.
3. **Declare (3).** The reward is `declare_scale · (1 − Δθ/π) − step_cost`, where Δθ is `error_rad(source_idx, heading_idx)`. Without `partial_credit`, it is `declare_scale − step_cost` if Δθ is 0 and `−step_cost` otherwise. The episode ends. Return `(None, reward, True)`. This applies on the last allowed action too: a declare as action `step_limit` earns its declaration reward.
4. **Any other action.** Update the heading with `apply_action`. The reward is `−step_cost`.
   - If t equals `step_limit`, the episode ends with no declaration reward. Return `(None, reward, True)`.
   - Otherwise take a reading at the new heading and return `(obs, reward, False)`.

### Readings

At step t (0 for the initial reading, otherwise the count of actions so far):

```
r_itd, r_ild = front_end[room].reading(heading_idx=h, source_idx=s, burst_choice=burst_choice[t])
reading = (r_itd + sigma_us · itd_noise[t],  r_ild + ild_noise_ratio_db_per_us · sigma_us · ild_noise[t])
```

`burst_choice`, `itd_noise`, and `ild_noise` are the episode's draws (`u`, `z`, and `z_ild` in the seeding recipe). Both cues come from the same stored burst. The reading is always taken at the heading after the action, so a turn returns the reading at the new heading (§4.5, D15).

### `hidden_state()`

Returns `room`, `heading_idx`, `source_idx`, the last raw reading pair actually taken, and t. After the episode ends, the heading may have changed with no new reading, so the reading returned is the last one taken, not one at the final heading. It is for the harness's logs only (R4).

## 3. Front ends

| Front end | Where it is defined | Use |
|---|---|---|
| Table | `soundloc/table.py` ([acoustic_table.md](acoustic_table.md) §3) | All reported results |
| Formula | `soundloc/sound_environment.py`. Constructor takes `mic_spacing_m` (default 0.18) and `speed_of_sound_m_s` (default 343). Returns `formula_itd_us` for the cell and a synthetic ILD of 10 · sin φ dB (**New**), and ignores `burst_choice`. | Unit tests only (D39). Written fresh from §4.1, not taken from homework code. |

## 4. Speed

The environment handles one episode at a time and is not vectorized. Its tests print the measured speed per episode and per step with the table front end. Per-episode seeding dominates the cost of short episodes (Learning pilot: 61% of a check-rule episode), so steps per second alone misleads. The pilots' environment was fast enough for 400,000-episode runs in about 25 s.

## Acceptance tests

AT3 in spec.md §6 applies to this component. These add the build-level checks. All use the formula front end with one training room unless they say otherwise.

### AT15. Rewards and endings match §4.6
- **Setup:** σ = 0, default settings, starts set with `_reset_to`.
- **Pass:**
  1. From each of the 1,600 start cells, turning the short way and then declaring returns exactly `declare_scale − (d + 1)`, where d is `error_steps` at the start. The mean over all cells is 989.
  2. Declaring at once from each start cell returns `declare_scale · (1 − d/20) − 1`. The mean over all cells is 499. Without `partial_credit`, it returns `declare_scale − 1` at the source and −1 from every other heading.
  3. Fifty listens in a row end the episode on the fiftieth with a total return of −50, `done` true, and no reading.
  4. Declaring one step away from the source returns 949.
  5. Forty-nine listens followed by a declare at the source return 1000 − 50 = 950: the declare on the last allowed action earns its reward.

### AT16. Readings follow actions
- **Setup:** σ = 0.
- **Pass:**
  1. The initial reading equals the formula pair at the starting cell.
  2. After turn left, the reading equals the formula pair at the cell one heading to the left of the start. The same holds for turn right.
  3. After listen, the reading equals the formula pair at the unchanged cell.
  4. `step` returns exactly three values: a pair of two floats (or `None` when done), a float, and a bool.
  5. With the table front end and a small test table, the reading at step t is `(itd_us[h][s][k], ild_db[h][s][k])` with k = floor(burst_choice[t] · K), and with two test tables the room follows the draw.

### AT17. Internal noise is added as specified
- **Pass:**
  1. For one episode and one fixed action sequence, the readings at σ = 40 minus those at σ = 0 equal twice the readings at σ = 20 minus those at σ = 0, to within 1e-9, for both cues.
  2. Over 20,000 training episodes at σ = 20 µs and ρ = 0.025 dB/µs, the initial reading minus the formula has, for ITD, mean within 1 µs of 0 and standard deviation within 5% of 20 µs, and for ILD, mean within 0.05 dB of 0 and standard deviation within 5% of 0.5 dB.
  3. The ITD and ILD noise have a correlation below 0.02 in size.

### AT18. Misuse fails loudly
- **Pass:** an action outside 0–3, `True`, or `1.0` raises `ValueError`. `step` before `reset`, and `step` after the episode has ended, raise `RuntimeError`. `reset("test", …)` without a room, or `reset("train", …, room=…)`, raises `ValueError`. Invalid settings raise `ValueError` at construction.

## Out of scope

- Logging trajectories and running evaluation passes (harness component file, later).
- Hand-written baselines (agents component file, later; definitions in spec.md §4.9).
- Building the agent's state from readings. Each agent does that itself (§4.7).
- A moving source (D48).
