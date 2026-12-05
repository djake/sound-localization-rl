# Component: ITD/ILD function and lookup-table builder

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §4.1–§4.4, §4.11, §4.12, §5, tests AT1 and AT4–AT6, and [interfaces.md](interfaces.md) §2–§3.

**Modules:** `soundloc/cues.py`, `soundloc/table_builder.py`, `soundloc/table.py`.

## What this component is for

It turns a description of a room into the lookup table the agent's readings are drawn from (§4.4). It has two parts:

- **The cue function** takes the two ear recordings and returns the reading pair: the timing difference in µs and the level difference in dB. It must not depend on the simulator.
- **The table builder** simulates the room once for every head direction and source direction, runs the cue function on many noise bursts per position, and saves the results in the file format of [interfaces.md](interfaces.md) §3.

It covers both receivers: the simulated head (the core, §4.12) and point mics (for AT1 and tests).

Anything marked **New** was first written down here and especially needs review. Most build details come from the spikes and are cited.

## 1. Cue function (`soundloc/cues.py`)

```python
itd_us, ild_db = estimate_cues(x_left, x_right, fs_hz, estimator)
onset = detect_onset(x_left, x_right, fs_hz, estimator)        # sample index
itd_us = estimate_itd_us(x_left, x_right, fs_hz, max_lag_us, upsample=16, band_hz=None)
```

`estimator` is the `[estimator]` section of the table config. `estimate_cues` finds the onset once, then measures ITD and ILD from it.

| Item | Requirement |
|---|---|
| Inputs | Two 1-D float arrays of equal length, one per ear, and the sample rate |
| Output | `itd_us`: t_right − t_left in µs, positive when the sound reached the left ear first. `ild_db`: 10·log10(E_left / E_right), positive when the left ear is louder (§4.1). |
| Onset | The combined short-time level is the root-sum-square of the two ears' RMS over the last `onset_rms_ms`. The onset is the first sample where it reaches `onset_threshold` × its maximum over the recording, minus `onset_backoff_ms` (Head follow-up). |
| ITD window | `itd_window_ms` from the onset, with a Hann taper. Zero-padded if the recording is short. |
| ITD method | GCC-PHAT. Pinned details, so that two implementations agree (Room recheck): zero-pad both windows to 2N before the FFT so the correlation does not wrap; PHAT weighting divides by max(\|X\|, 1e-12 · max\|X\|); bins outside `itd_band_hz` are zeroed before the inverse FFT; upsample by `upsample` with a zero-padded inverse FFT. |
| Lag search | Upsampled lags within ±floor(`max_lag_us` × fs × `upsample` / 10⁶). |
| Peak choice | The **largest positive** correlation value, never the largest absolute value (§4.4). |
| Sub-sample step | A parabola through the peak and its two neighbors on the upsampled correlation, offset clamped to ±0.5. A peak at the edge of the search range takes its neighbors from just outside the range. |
| ILD | The energy (sum of squares) of each ear over `ild_window_ms` from the same onset, with no taper and all frequencies. |
| Errors | Raises `ValueError` for unequal lengths, an empty input, a signal that is all zeros, or an ILD window with zero energy in either ear. |
| Dependencies | numpy only. No pyroomacoustics import in this module. |

The module also provides the point-mic reference formula used by AT1 and the formula front end:

```python
formula_itd_us(*, source_idx, heading_idx, mic_spacing_m, speed_of_sound_m_s)   # (b/c) · sin φ, in µs
```

## 2. Table builder (`soundloc/table_builder.py`)

```
python -m soundloc.table_builder <table_config.toml> [--out DIR] [--jobs N]
```

`--out` defaults to `.cache/tables/`. The same work is available as a function, `build_table(config) -> (itd_us, ild_db, responses, meta)`, which the tests call directly.

### Steps

1. **Room.** A pyroomacoustics 3-D `ShoeBox` of `room.size_m` at `build.fs_hz`, with `max_order` from the config. Pass `speed_of_sound_m_s` to pyroomacoustics as well, so the room and the lag limit agree (Room recheck).
   - Named materials: one `pra.Material` per wall from `[room.materials]`. Their absorption varies by octave band, so pyroomacoustics simulates each band. This is why a material table costs about 4× a single-value table (Head+ILD pilot).
   - `rt60_target_s`: `pra.inverse_sabine(rt60_target_s, size_m, c=…)` gives one absorption value. Its `max_order` is ignored in favour of the config's.
   - `max_order = 0`: no reflections.
2. **Sources.** One source per grid direction s, at `head_position_m + distance_m · (cos θ_s, sin θ_s, 0)`. All sources are at the head's height. **Clearance (New):** every source position must be at least 0.3 m from every wall, or the builder refuses the config. (HO3's nearest source is 0.35 m from a wall.)
3. **Receiver, for each heading h,** with ĥ the grid angle of h.
   - **Head:** both ears at `head_position_m`, using pyroomacoustics' `MeasuredDirectivityFile` for the MIT KEMAR with `interp_order=None` (nearest measured direction), rotated by ĥ about the vertical axis (`Rotation3D([ĥ], "z", degrees=True)`).
   - **Point mics:** the left mic at `head_position_m + (mic_spacing_m / 2) · (−sin ĥ, cos ĥ, 0)`, the right mic at the opposite offset.
4. **Responses: the 100 ms shortcut.** Before computing responses, switch off image sources that arrive more than `response_ms` after the direct sound (through `room.visibility`), then compute them. This makes a head table minutes instead of hours. It relies on a pyroomacoustics internal and was verified on 0.10.1 only, so the version is pinned (Head follow-up, Head+ILD pilot). Drop the first `frac_delay_length // 2` samples of every response (40 samples, 0.83 ms), the lead added by pyroomacoustics' fractional-delay filter, so time 0 is emission (Room recheck). Keep the first `response_ms` of each.
5. **Readings, for each cell (h, s) and each k in 0 … K − 1.**
   1. Draw a fresh white-noise burst of `burst_ms` from the cell's own generator (below).
   2. Convolve it with the cell's left and right responses.
   3. If `mic_snr_db` is a number, add noise to both ears as one (2, N) array, scaled to that ratio against the mean power of the two clean signals.
   4. `itd_us[h][s][k], ild_db[h][s][k] = estimate_cues(left, right, fs_hz, estimator)`.
6. **Measured reverberation.** When there are reflections, measure T30 per octave band with `room.measure_rt60()` for every (ear, source) and heading, and average over all of them. Store each octave and the mean of the 500 Hz–4 kHz octaves (§4.2).
7. **Save** in the format of [interfaces.md](interfaces.md) §3.

### Randomness

Each cell has its own generator, so cells can be built in any order or in parallel and give the same result:

```python
np.random.Generator(np.random.PCG64(
    np.random.SeedSequence(entropy=build_seed, spawn_key=(heading_idx, source_idx))))
```

Within a cell, burst k is drawn before burst k + 1, and for each burst the source samples are drawn before any mic noise.

### Size and speed

- Readings: 40 × 40 × 200 × 2 float32 values, about 2.6 MB. Stored responses add about 68 MB at 110 ms.
- Measured on this laptop (Head+ILD pilot, machine shared, so upper bounds): about 17 core-minutes per material room, 24.5 for the smaller HO3, about 3 for echo-free. Storing 110 ms of responses adds about 20% (HO4: 20.5). A single absorption value takes an estimated 5–6.
- Memory is about 1.3 GB per worker. `--jobs N` splits headings across N processes and must not change the result.
- The builder prints progress at least once per heading, and prints the measured RT60 and the output path at the end.

### Sound tables (E0)

Before a room table is used for results, it must pass AT6 against the echo-free table built with the same receiver and estimators.

## 3. Table loader (`soundloc/table.py`)

```python
table = load_table(path)      # table.itd_us, table.ild_db, table.meta, table.sha256
```

`load_table` checks the file against [interfaces.md](interfaces.md) §3 and raises `ValueError` with a clear message if anything is missing or the wrong shape or type. It also provides the table front end used by the environment:

```python
table.reading(heading_idx=h, source_idx=s, u=u)   # (itd_us[h][s][k], ild_db[h][s][k]), k = floor(u · K)
```

It can load without the stored responses, for speed.

## Parameters

Every value comes from the table config ([interfaces.md](interfaces.md) §2). The defaults are set in spec.md §4.2–§4.4 and §4.12 and are not repeated here.

## Acceptance tests

AT1 and AT4–AT6 in spec.md §6 apply to this component. These add the build-level checks.

### AT10. The ITD function recovers known delays
- **Covers:** `estimate_itd_us`
- **Setup:** a 100 ms white-noise signal at 48 kHz for the left channel. The right channel is the same signal delayed by a known amount, applied as a phase shift in the frequency domain so that fractions of a sample are exact.
- **Pass:** for delays of 0, +100, +123.4, −371, +500, and +770 µs, with `max_lag_us` = 1000, the estimate is within 1 µs of the true delay and has its sign, both with no band limit and with 200 Hz–8 kHz.

### AT11. The ITD function ignores a negative peak
- **Covers:** `estimate_itd_us` (§4.4, a bug found in the old, now deleted `sim/` code)
- **Setup:** as AT10, but the right channel is the left channel delayed by 200 µs and multiplied by −1. The strongest correlation is then negative, at 200 µs.
- **Pass:** the estimate is more than 5 µs away from 200 µs. This test does not claim the function handles inverted channels correctly, only that it does not take the negative peak.

### AT12. Building a table is repeatable
- **Covers:** builder randomness
- **Setup:** a small config (for speed: a single absorption value with RT60 target 0.2 s, 8 readings per cell).
- **Pass:**
  1. Two builds of the same config give identical `itd_us` and `ild_db` arrays.
  2. A build with `--jobs 1` and a build with any `--jobs N` > 1 give identical arrays.
  3. Changing `build.seed` changes at least one reading in a room with reflections.

### AT13. The table file follows the contract
- **Covers:** builder output and `load_table`
- **Pass:**
  1. A built table loads with `allow_pickle=False` and passes `load_table`.
  2. `itd_us` and `ild_db` are float32 with shape (40, 40, K), every value is finite, and no ITD exceeds `max_lag_us` in size by more than 1 µs.
  3. `meta_json` has every key listed in [interfaces.md](interfaces.md) §3, and `rt60_measured_s` is a positive number when the room has reflections.
  4. `load_table` raises `ValueError` for a file with a missing entry, a wrong shape, or a wrong `schema_version`.
  5. `table.reading(…, u=0)` returns reading 0 and `u` just below 1 returns reading K − 1, for both cues.
  6. A config whose sources come closer than 0.3 m to a wall is refused.

### AT21. The ILD estimator measures known level differences
- **Covers:** `estimate_cues`, ILD part
- **Setup:** a 50 ms white-noise burst preceded by 10 ms of silence. Left = g · x, right = x.
- **Pass:**
  1. For g giving +6.0, 0, and −12.0 dB, the ILD is within 0.01 dB of the true value and has its sign.
  2. Adding a loud signal to one channel only after the end of the ILD window leaves the ILD unchanged to 1e-9 dB.
  3. The detected onset is within 0.6 ms of the true start of the burst.

## Out of scope

- Sounds other than white noise (D40).
- Level differences by frequency band (§3.3).
- Adding the internal noise. The environment does that at run time.
- Figures comparing tables (E0). Those belong to the analysis component.
