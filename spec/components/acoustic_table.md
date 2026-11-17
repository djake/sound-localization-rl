# Component: ITD function and lookup-table builder (point mics)

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §4.1–§4.4, §4.11, §5, tests AT1, AT4, AT6, and [interfaces.md](interfaces.md) §2–§3.

**Modules:** `soundloc/itd.py`, `soundloc/table_builder.py`, `soundloc/table.py`.

## What this component is for

It turns a description of a room into the lookup table the agent's readings are drawn from (§4.4). It has two parts:

- **The ITD function** takes the two microphone recordings and returns one number, the timing difference in µs. The same function will run on real recordings if hardware is built (§4.11), so it must not depend on the simulator.
- **The table builder** simulates the room once for every head direction and source direction, runs the ITD function on many noise bursts per position, and saves the results in the file format of [interfaces.md](interfaces.md) §3.

This file covers the default point-mic receiver. The optional head (§4.12, OQ21) would be a later addition to the builder and is not specified here.

Anything marked **New** was first written down here and especially needs review.

## 1. ITD function (`soundloc/itd.py`)

```python
itd_us = estimate_itd_us(x_left, x_right, fs_hz, max_lag_us, upsample=16)
```

| Item | Requirement |
|---|---|
| Inputs | Two 1-D float arrays of equal length, one per microphone, and the sample rate |
| Output | One float: t_right − t_left in µs. Positive when the sound reached the left microphone first (§4.1). |
| Method | GCC-PHAT (§4.4): cross-correlate the two signals in the frequency domain, keeping phase and discarding magnitude. |
| Sub-sample accuracy | Upsample the correlation by `upsample` using a zero-padded inverse FFT, then fit a parabola through the peak and its two neighbors. **New:** the spec says "parabolic", the spikes used 16× upsampling alone, and this uses both. |
| Lag search | Only lags within ±`max_lag_us` are considered. |
| Peak choice | The **largest positive** correlation value, never the largest absolute value (§4.4). |
| Errors | Raises `ValueError` for unequal lengths, an empty input, or a signal that is all zeros. |
| Dependencies | numpy only. No pyroomacoustics import in this module. |

`spikes/kemar_head/spike_kemar.py` has a `gcc_phat` function with this sign convention and peak choice. It is a reference for the method, not code to copy unchanged, since it lacks the parabola step and the error checks.

The module also provides the reference formula used by AT1 and the report:

```python
formula_itd_us(source_idx, heading_idx, mic_spacing_m, speed_of_sound_m_s)   # (b/c) · sin φ, in µs
```

## 2. Table builder (`soundloc/table_builder.py`)

```
python -m soundloc.table_builder <table_config.toml> [--out DIR] [--jobs N]
```

`--out` defaults to `.cache/tables/`. The same work is available as a function, `build_table(config) -> (itd_us, meta)`, which the tests call directly.

### Steps

1. **Room.** A pyroomacoustics 3-D `ShoeBox` of `room.size_m` at `build.fs_hz` (§4.2).
   - If `rt60_target_s` is 0: `max_order = 0`, so there are no reflections.
   - Otherwise: `pra.inverse_sabine(rt60_target_s, size_m)` gives the wall absorption and `max_order`, as in `spikes/reverb_itd/spike.py`.
2. **Sources.** One source per grid direction s, at `head_position_m + distance_m · (cos θ_s, sin θ_s, 0)`, where θ_s is the grid angle of s. All sources are at the head's height.
3. **Microphones, for each heading h.** With ĥ the grid angle of h, the left mic is at `head_position_m + (mic_spacing_m / 2) · (−sin ĥ, cos ĥ, 0)` and the right mic is at the same offset with the opposite sign. The head turns about the midpoint between the mics (§4.2).
4. **Impulse responses.** For each heading, compute the room's response from every source to both mics. That is 40 simulations of 40 sources each.
5. **Readings, for each cell (h, s) and each k in 0 … K − 1.**
   1. Draw a fresh white-noise burst of `burst_ms` from the cell's own generator (below).
   2. Convolve it with the cell's left and right responses.
   3. Keep the first `window_ms` of each result, counted from the moment the burst is emitted, zero-padding if short. **New:** the spec does not state the window. This is the calibration spike's choice (a 50 ms burst plus 50 ms of echo tail).
   4. If `mic_snr_db` is a number, add independent white Gaussian noise to each mic, scaled to that ratio against the mean power of the two clean windowed signals (§4.3, as in the calibration spike).
   5. `itd_us[h][s][k] = estimate_itd_us(left, right, fs_hz, max_lag_us)`.
6. **Lag limit.** If the config says `"b_over_c"`, `max_lag_us` is `mic_spacing_m / speed_of_sound_m_s` in µs (§4.4).
7. **Measured reverberation.** When there are reflections, measure RT60 from the simulated responses with `room.measure_rt60()`, average it, and store it in the metadata (§4.2).
8. **Save** in the format of [interfaces.md](interfaces.md) §3.

### Randomness

Each cell has its own generator, so cells can be built in any order or in parallel and give the same result (**New**):

```python
np.random.Generator(np.random.PCG64(
    np.random.SeedSequence(entropy=build_seed, spawn_key=(heading_idx, source_idx))))
```

Within a cell, burst k is drawn before burst k + 1, and for each burst the source samples are drawn before any mic noise.

### Size and speed

- A table is 40 × 40 × 200 float32 values, about 1.3 MB.
- On one laptop core the calibration spike measured 5–15 minutes per room (§4.4). `--jobs N` splits the cells across N processes and must not change the result.
- The builder prints progress at least once per heading, and prints the measured RT60 and the output path at the end.

## 3. Table loader (`soundloc/table.py`)

```python
table = load_table(path)      # table.itd_us, table.meta, table.sha256
```

`load_table` checks the file against [interfaces.md](interfaces.md) §3 and raises `ValueError` with a clear message if anything is missing or the wrong shape or type. It also provides the table front end used by the environment:

```python
table.reading_us(heading_idx, source_idx, u)   # itd_us[heading_idx][source_idx][floor(u · K)]
```

## Parameters

Every value comes from the table config ([interfaces.md](interfaces.md) §2). The defaults are set in spec.md §4.2–§4.4 and are not repeated here.

## Acceptance tests

AT1, AT4, and AT6 in spec.md §6 apply to this component. These add the build-level checks.

### AT10. The ITD function recovers known delays
- **Covers:** `estimate_itd_us`
- **Setup:** a 100 ms white-noise signal at 48 kHz for the left channel. The right channel is the same signal delayed by a known amount, applied as a phase shift in the frequency domain so that fractions of a sample are exact.
- **Pass:** for delays of 0, +100, +123.4, −371, and +500 µs, with `max_lag_us` = 525, the estimate is within 1 µs of the true delay and has its sign. A quick check of this method gave errors under 0.1 µs.

### AT11. The ITD function ignores a negative peak
- **Covers:** `estimate_itd_us` (§4.4, the bug noted in `sim/`)
- **Setup:** as AT10, but the right channel is the left channel delayed by 200 µs and multiplied by −1. The strongest correlation is then negative, at 200 µs.
- **Pass:** the estimate is more than 5 µs away from 200 µs. A function that takes the largest absolute value returns 200 µs and fails.

### AT12. Building a table is repeatable
- **Covers:** builder randomness
- **Setup:** a small config (for speed: RT60 target 0.2 s, 8 readings per cell).
- **Pass:**
  1. Two builds of the same config give identical `itd_us` arrays.
  2. A build with `--jobs 1` and a build with `--jobs 4` give identical `itd_us` arrays.
  3. Changing `build.seed` changes at least one reading in a room with reflections.

### AT13. The table file follows the contract
- **Covers:** builder output and `load_table`
- **Pass:**
  1. A built table loads with `allow_pickle=False` and passes `load_table`.
  2. `itd_us` is float32 with shape (40, 40, K), every value is finite, and no value exceeds `max_lag_us` in size by more than 1 µs (the parabola step can overshoot slightly).
  3. `meta_json` has every key listed in [interfaces.md](interfaces.md) §3, and `rt60_measured_s` is a positive number when the room has reflections.
  4. `load_table` raises `ValueError` for a file with a missing entry, a wrong shape, or a wrong `schema_version`.
  5. `table.reading_us(h, s, u)` returns reading 0 for u = 0 and reading K − 1 for u just below 1.

## Out of scope

- The simulated head receiver (§4.12). It needs a different lag limit and analysis window, and waits on OQ21.
- Sounds other than white noise (OQ14).
- Level differences or any feature other than ITD (D5).
- Adding the internal noise ε_t. The environment does that at run time.
- Figures comparing the table with the formula (E0). Those belong to the analysis component.
