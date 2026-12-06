# Component: grid helpers and random streams

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §3.4 (R3, R5), §4.1, §4.2, §4.4, §4.5, §4.8, §5, and [interfaces.md](interfaces.md).

**Modules:** `soundloc/grid.py`, `soundloc/seeding.py`. Both use numpy only and import nothing else from the project.

## What this component is for

Two small pieces that every other component leans on.

- **Grid helpers** do all the angle arithmetic in one place, so that no other module has to handle wrap-around (39 + 1 = 0) or remember which way is left.
- **Random streams** decide, ahead of time, every random number an episode will use. This is what makes two agents on the same seed face the same episodes and the same noise (R5), whatever they do.

Anything marked **New** was first written down here and especially needs review.

## 1. Grid helpers (`soundloc/grid.py`)

Directions are integer grid indices 0 to n − 1, where n is `n_directions` (40) and index i means i × 360/n degrees, counter-clockwise (§4.1, §5). Every function takes `n` as a keyword with default 40 and requires n to be even, so that "directly behind" is on the grid.

| Function | Returns |
|---|---|
| `wrap_idx(i)` | i mod n, always in 0 … n − 1 |
| `idx_to_deg(idx)` | Angle in degrees, in [0, 360) |
| `idx_to_rad(idx)` | Angle in radians, in [0, 2π) |
| `deg_to_idx(deg)` | The grid index for an angle in degrees. Wraps first (360 → 0, −9 → 39). Raises `ValueError` if the angle is more than 1e-6° from a grid angle. |
| `relative_idx(*, source_idx, heading_idx)` | (source − heading) mod n. 0 is straight ahead, n/2 is directly behind. |
| `signed_steps(*, source_idx, heading_idx)` | The same direction as a signed count in −(n/2 − 1) … n/2. Positive means the source is to the left. Directly behind is +n/2. This is φ of §4.1 in grid steps. |
| `relative_angle_rad(*, source_idx, heading_idx)` | φ in (−π, π] |
| `error_steps(a_idx, b_idx)` | Steps between two directions the short way round, 0 … n/2 |
| `error_rad(a_idx, b_idx)` | The same in radians. This is Δθ in the reward (§4.6). |
| `apply_action(heading_idx, action)` | The heading after an action, using the action codes in [interfaces.md](interfaces.md) §4. Turn left adds 1. Listen and declare leave it unchanged. |

Functions that take both a source and a heading take them as keyword-only arguments ([interfaces.md](interfaces.md) §1). All functions accept Python ints and return Python ints or floats. An index outside 0 … n − 1 passed to anything except `wrap_idx` raises `ValueError`.

## 2. Random streams (`soundloc/seeding.py`)

### The rule

All of an episode's environment randomness is drawn up front, from a generator that depends only on (seed, split, episode number). Nothing the agent does can change it. The agent's own randomness comes from a separate generator.

### Episode draws

```python
draws = episode_draws(seed, split, episode_idx, step_limit, n_rooms, n=40)
# draws.a, draws.b : ints in 0 … n − 1
# draws.u          : float64 array, length step_limit + 1, values in [0, 1)
# draws.z          : float64 array, length step_limit + 1, standard normal (ITD noise)
# draws.z_ild      : float64 array, length step_limit + 1, standard normal (ILD noise)
# draws.room       : int in 0 … n_rooms − 1
```

The recipe is fixed exactly, so that every implementation produces the same numbers (**New**). In the code the draws have descriptive names (D56): `a` is `start_heading_idx`, `b` is `training_source_idx`, `u` is `burst_choice`, `z` is `itd_noise`, `z_ild` is `ild_noise`, and `room` is `training_room_idx`. The ILD noise and the room are drawn **after** the original four draws, so `a`, `b`, `u`, and `z` are the same as before ILD and rooms were added, and `z_ild` does not depend on the number of rooms.

```python
SPLIT_ID = {"train": 0, "val": 1, "test": 2}
ss  = np.random.SeedSequence(entropy=seed, spawn_key=(0, SPLIT_ID[split], episode_idx))
rng = np.random.Generator(np.random.PCG64(ss))
a = int(rng.integers(0, n))
b = int(rng.integers(0, n))
u = rng.random(step_limit + 1)
z = rng.standard_normal(step_limit + 1)
z_ild = rng.standard_normal(step_limit + 1)
room = int(rng.integers(0, n_rooms))
```

The caller passes the run's `seed` for the `"train"` split and its `eval_seed` for `"val"` and `"test"` ([interfaces.md](interfaces.md) §2). `n_rooms` is the number of training rooms.

### How the environment uses the draws

| Draw | Use |
|---|---|
| `a`, `b` in training | `heading_idx = a`, `source_idx = b`. Independent and uniform (§4.5). |
| `a` in validation and test | `heading_idx = a`, and `source_idx = wrap_idx(a + episode_idx mod n)`. The starting direction is then `episode_idx mod n`, so every block of n episodes covers each starting direction once (§4.8). `b` is not used. |
| `room` in training | The training room for the episode, an index into the run's `tables.train` list. |
| Room in validation | Not drawn. `room = (episode_idx // n) mod n_rooms`: one room per block of n episodes, so starts stay balanced within each room. A validation pass of 1,120 episodes gives 7 blocks per room (§4.8). |
| Room in test | Not drawn. The harness names the room, and every room uses the same episodes. |
| `u[t]` | Chooses which stored reading the table returns at step t. Both cues come from that reading ([interfaces.md](interfaces.md) §4). |
| `z[t]`, `z_ild[t]` | The internal noise at step t: `sigma_us` × `z[t]` for ITD and `ild_noise_ratio_db_per_us` × `sigma_us` × `z_ild[t]` for ILD (§4.4) |

Step 0 is the initial reading. Step t ≥ 1 is the reading after the t-th action.

Two consequences worth knowing:

- Two agents that take the same actions get identical readings. Once their actions differ they are at different headings, so `u[t]` picks from different table cells and their readings differ, as R5 intends.
- Runs at different noise levels share the same `z` and `z_ild`. A run at another noise level (none is planned; D57) would therefore use the same noise pattern scaled up or down, which removes one source of chance difference between noise levels. **New.**

### Agent stream

```python
rng = agent_rng(seed)
# np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=seed, spawn_key=(1,))))
```

Exploration, initial values, and any other agent-side randomness use this generator only.

### A limit on reproducibility

NumPy keeps its bit generators stable across versions but does not promise that `Generator` methods produce the same numbers in every release. Results are therefore reproducible only on one numpy version. The project should pin numpy, and each run records the version it used. **New.**

## Acceptance tests

AT2 and AT3 in spec.md §6 already cover the round trips and the same-seed guarantee. These add the build-level checks.

### AT7. Left, right, and turning follow the sign convention
- **Covers:** `soundloc/grid.py`
- **Pass:**
  1. For every pair of indices, `signed_steps` lies in −19 … 20, equals +20 exactly when the two are opposite, and `wrap_idx(heading_idx + signed_steps)` equals `source_idx`.
  2. With the heading at 0, sources at indices 1 … 19 give positive `signed_steps` and sources at 21 … 39 give negative.
  3. `error_steps` equals the absolute value of `signed_steps` for every pair and is the same in both orders.
  4. `apply_action` with turn left moves the heading from 39 to 0, and with turn right from 0 to 39. Listen and declare leave it unchanged.
  5. After a left turn, `signed_steps` to a fixed source drops by 1, except that −19 becomes +20.

### AT8. Episode draws are fixed in advance
- **Covers:** `soundloc/seeding.py` (R5)
- **Pass:**
  1. Two calls with the same arguments return identical draws.
  2. Changing only the seed, only the split, or only the episode number changes the draws.
  3. Asking for episode 5 and then episode 3 gives the same result for episode 3 as asking for it first. The function keeps no state.
  4. Drawing any amount from `agent_rng(seed)` does not change what `episode_draws` returns for the same seed.
  5. `u`, `z`, and `z_ild` have length `step_limit + 1`, and every `u` is in [0, 1).
  6. Expected values, recorded once with the pinned numpy version, still match. Recorded with numpy 2.5.4 (step limit 50):
     - `episode_draws(20261116, "test", 0, 50, …)`: a = 29, b = 38, u[0] = 0.98271501843…, z[0] = 0.34059909270… (Room recheck)
     - `episode_draws(7, "train", 3, 50, …)`: a = 20, b = 39, u[0] = 0.344005958313, z[0] = −0.068573534509 (Learning pilot)

### AT9. Evaluation starts are balanced
- **Covers:** the start rule for validation and test (§4.8)
- **Pass:** for the `"val"` and `"test"` splits, in every block of 40 consecutive episodes that begins at a multiple of 40, the starting direction `relative_idx(source_idx=…, heading_idx=…)` takes each value 0 … 39 exactly once, and the starting headings are not all the same.

### AT19. Rooms are drawn and balanced as specified
- **Covers:** the room draw and the validation room rule
- **Pass:**
  1. `a`, `b`, `u`, and `z` are identical for `n_rooms` = 1 and `n_rooms` = 4, and so is `z_ild`.
  2. Over 40,000 training episodes with 4 rooms, each room's share is within 1 percentage point of 25%.
  3. In a 1,120-episode validation pass with 4 rooms, each room gets exactly 7 blocks of 40, and each block passes AT9.
  4. Over 20,000 episodes, the correlation between `z` and `z_ild` is below 0.02 in size.

## Out of scope

- Applying the draws: the environment does that ([environment.md](environment.md)).
- Randomness inside the table builder, which has its own seeding ([acoustic_table.md](acoustic_table.md)).
- Any conversion to degrees for plots or logs beyond `idx_to_deg`.
