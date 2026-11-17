# Component: environment

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §3.4 (R3–R5), §4.4–§4.6, §4.8, §4.11, test AT3, and the component files [interfaces.md](interfaces.md) and [grid_and_seeding.md](grid_and_seeding.md).

**Module:** `soundloc/env.py`. It uses numpy, `soundloc/grid.py`, and `soundloc/seeding.py`. It does not import pyroomacoustics.

## What this component is for

The environment runs one episode at a time. It keeps track of where the head is pointing and where the source is, hands the agent one timing reading after each action, and works out the reward. It is the same for every agent, and it never tells the agent anything except the reading, the reward, and whether the episode is over.

It gets its raw readings from an acoustic front end ([interfaces.md](interfaces.md) §4), so the same environment runs on a lookup table, on hardware, or on the formula.

Anything marked **New** was first written down here and especially needs review.

## 1. Construction

```python
env = SoundEnv(front_end, env_config, seed, eval_seed, n_directions=40)
```

`env_config` is the `[env]` section of the run config ([interfaces.md](interfaces.md) §2). The values are set in spec.md §4.4 and §4.6.

| Setting | Meaning | Checked at construction |
|---|---|---|
| `sigma_us` | Internal noise σ (§4.4) | ≥ 0 |
| `step_limit` | Most actions in one episode (§4.6) | ≥ 1 |
| `declare_scale` | The reward for a perfect declaration (§4.6) | > 0 |
| `step_cost` | The cost of each action (§4.6) | ≥ 0 |
| `train_start_rule` | How training episodes start. Only `"uniform"` is defined (§4.5). | **New.** A place for another rule if OQ18 chooses to start centered more often. |

## 2. Episode rules

### `reset(split, episode_idx)`

1. Get the episode's draws: `episode_draws(s, split, episode_idx, step_limit)`, where `s` is `seed` for `"train"` and `eval_seed` for `"val"` and `"test"`.
2. Set the starting heading and source from the draws, by the start rule in [grid_and_seeding.md](grid_and_seeding.md) §2.
3. Set the action count t to 0.
4. Take the initial reading (below) and return it.

### `step(action)`

1. An action that is not 0, 1, 2, or 3 raises `ValueError`. A call after the episode has ended, or before the first `reset`, raises `RuntimeError`.
2. Add 1 to t.
3. **Declare (3).** The reward is `declare_scale · (1 − Δθ/π) − step_cost`, where Δθ is `error_rad(source_idx, heading_idx)`. The episode ends. Return `(None, reward, True)`.
4. **Any other action.** Update the heading with `apply_action`. The reward is `−step_cost`.
   - If t equals `step_limit`, the episode ends with no declaration reward. Return `(None, reward, True)`.
   - Otherwise take a reading at the new heading and return `(obs_us, reward, False)`.

### Readings

At step t (0 for the initial reading, otherwise the count of actions so far):

```
r_t = front_end.reading_us(heading_idx, source_idx, u[t])
o_t = r_t + sigma_us · z[t]
```

`u` and `z` are the episode's draws. The reading is always taken at the heading after the action, so a turn returns the reading at the new heading (§4.5, D15).

### `hidden_state()`

Returns `heading_idx`, `source_idx`, the last raw reading `r_t`, and t. It is for the harness's logs only (R4). Nothing in the agent-facing return values carries this information.

## 3. Front ends

| Front end | Where it is defined | Use |
|---|---|---|
| Table | `soundloc/table.py` ([acoustic_table.md](acoustic_table.md) §3) | All reported results |
| Formula | `soundloc/env.py`: returns `formula_itd_us` for the cell and ignores `u` | ⚠ OQ20. Fast tests of the environment that need no table. Whether it may also be used for pilots is the open question. Written fresh from §4.1, not taken from homework code. |
| Hardware | Not specified (S2) | |

## 4. Speed

The environment handles one episode at a time and is not vectorized (**New**). Its tests print the measured steps per second with the table front end. No target is set yet, because the training budget is open (OQ8).

## Acceptance tests

AT3 in spec.md §6 applies to this component. These add the build-level checks. All use the formula front end unless they say otherwise.

### AT15. Rewards and endings match §4.6
- **Setup:** σ = 0, default settings.
- **Pass:**
  1. From each of the 1,600 start cells, turning the short way and then declaring returns exactly `declare_scale − (d + 1)`, where d is `error_steps` at the start. The mean over all cells is 989.
  2. Declaring at once from each start cell returns `declare_scale · (1 − d/20) − 1`. The mean over all cells is 499.
  3. Fifty listens in a row end the episode on the fiftieth with a total return of −50, `done` true, and no reading.
  4. Declaring one step away from the source returns 949.

### AT16. Readings follow actions
- **Setup:** σ = 0.
- **Pass:**
  1. The initial reading equals the formula at the starting cell.
  2. After turn left, the reading equals the formula at the cell one heading to the left of the start. The same holds for turn right.
  3. After listen, the reading equals the formula at the unchanged cell.
  4. `step` returns exactly three values, and none of them reveals the heading or the source.
  5. With the table front end and a small test table, the reading at step t is `itd_us[heading][source][floor(u[t] · K)]`.

### AT17. Internal noise is added as specified
- **Pass:**
  1. For one episode and one fixed action sequence, the readings at σ = 40 minus those at σ = 0 are exactly twice the readings at σ = 20 minus those at σ = 0.
  2. Over 20,000 training episodes at σ = 20, the initial reading minus the formula has a mean within 1 µs of 0 and a standard deviation within 5% of 20 µs.

### AT18. Misuse fails loudly
- **Pass:** an action outside 0–3 raises `ValueError`. `step` before `reset`, and `step` after the episode has ended, raise `RuntimeError`. Invalid settings raise `ValueError` at construction.

## Out of scope

- Logging trajectories and running evaluation passes (harness component file, later).
- Hand-written baselines (after OQ19).
- Building the agent's state from readings. Each agent does that itself (§4.7).
- A moving source (S1) and motor errors (S2).
