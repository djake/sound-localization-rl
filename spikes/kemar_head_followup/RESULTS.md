# Spike: simulated head follow-up (rotation, laptop build time, early-sound ITD)

*Run 2026-11-17 on the team laptop. A throwaway test, not project code. It follows up the [first head test](../kemar_head/RESULTS.md) on the three gaps listed in spec §4.12 "Limits of the test".*

## Question

Before the team decides on OQ21 (use the simulated head or not):

- **A.** Does the head still give correct readings when it turns?
- **B.** How long does a head table really take to build on this laptop?
- **C.** What exactly should the "early sound" ITD estimator be? The first test said "use roughly the first 10 ms" but never pinned down the window, and it placed the window using the known emission time, which a real rig doesn't know.

**Terms used below.** *ITD* is the arrival-time difference between the ears, t_right − t_left, in µs. It is positive when the sound is on the listener's left (spec §4.1). An *impulse response* is what one microphone records when the source emits a single click. Simulating a recording means convolving a noise burst with the impulse response. *GCC-PHAT* is the standard way to read ITD from two recordings: it cross-correlates them after flattening their spectra. *1 sample* at 48 kHz is 20.8 µs, which is the tolerance the draft acceptance tests use. A *cell* is one (head heading, source direction) pair, and a table has 40 × 40 = 1,600 cells. The *echo-free* room is pyroomacoustics with `max_order = 0`, so there are no reflections.

## Setup

Same room and geometry as the first head test and the [calibration test](../reverb_itd/RESULTS.md):

| Parameter | Value |
|---|---|
| Room | 6 × 5 × 3 m shoebox. Echo-free (max_order 0) and RT60 target 0.4 s via `pra.inverse_sabine` (wall absorption 0.288, max_order 53) |
| Head position | (2.6, 2.2, 1.2) m |
| Sources | 1.75 m from the head center, at head height, 40 directions 9° apart, on the same grid as the 40 headings |
| Signal | 48 kHz, fresh 50 ms white-noise bursts, recordings kept to 100 ms from emission |
| Head | MIT KEMAR, normal pinna, `MeasuredDirectivityFile(..., interp_order=None)`, both ears at the head center, left/right directivities rotated by `Rotation3D([heading_deg], "z", degrees=True)` |
| Point mics | 0.18 m apart, rotated about their midpoint, as in [acoustic_table.md](../../spec/components/acoustic_table.md) step 3 |
| ITD | GCC-PHAT, 16× upsampled correlation (1.3 µs steps), largest positive peak. Lag limit ±1 ms for the head, ±b/c = ±525 µs for point mics. No parabola step (same as both earlier spikes) |
| Threads | one thread per process (`PRA_NUM_THREADS=1`), at most 4 worker processes |

**Reproduce** (from the repo root; about 20 minutes in all):

```
.venv/bin/pip install --no-deps -r spikes/kemar_head_followup/requirements.txt
.venv/bin/python spikes/kemar_head_followup/a_rotation.py                 # A: ~1.5 min (+45 s SOFA download once)
.venv/bin/python spikes/kemar_head_followup/b_timing.py early             # B: first 100 ms of all 1,600 cells, both receivers, ~1.5 min
.venv/bin/python spikes/kemar_head_followup/b_timing.py full head 1 0     # B: full-length timing (~4 min); see b_timing.py for the 2- and 4-worker runs
.venv/bin/python spikes/kemar_head_followup/b_timing.py verify
.venv/bin/python spikes/kemar_head_followup/b_timing.py reading           # B: cost of one reading
.venv/bin/python spikes/kemar_head_followup/c_arrival.py                  # C: where the direct sound lands
.venv/bin/python spikes/kemar_head_followup/c_explore_variants.py         # C: taper/band exploration, heading 0
for m in head points; do
  .venv/bin/python spikes/kemar_head_followup/c_onset.py $m --room echo-free
  .venv/bin/python spikes/kemar_head_followup/c_onset.py $m               # ~6 min each, 4 workers
done
.venv/bin/python spikes/kemar_head_followup/c_analyze.py                  # c_summary.json
.venv/bin/python spikes/kemar_head_followup/c_figure.py
.venv/bin/python spikes/kemar_head_followup/c_at5_recommended.py
.venv/bin/python spikes/kemar_head_followup/c_tables.py                   # the tables below
```

The 20 dB mic-noise check uses `c_onset.py <model> [--room echo-free] --snr 20 --tag snr20 [--headings 0,10,20,30]` followed by `c_analyze.py snr20`.

Versions: Python 3.12.11, numpy 2.5.4, scipy 1.18.1, pyroomacoustics 0.10.1, slab 1.8.2, python-sofa 0.2.0, netCDF4 1.7.5.1.post1. `pip` wanted to pull in `sounddevice`/`soundfile` for slab, so the three packages were installed with `--no-deps`, plus netCDF4's two missing dependencies (`cftime`, `certifi`). numpy, scipy and pyroomacoustics were not changed. Machine: Apple M3 Pro (5 performance + 6 efficiency cores, 18 GB RAM), macOS 15.7. Two other agents were running on the laptop throughout (load average 4–11), so the timings below are a little pessimistic.

## Findings

### A. A turning head works

| Check | Result | Draft target |
|---|---|---|
| **AT4**: echo-free cells with the same relative direction (source − heading, mod 40) agree | **0.0 µs** largest disagreement, head and point mics, all 40 × 40 cells | within 2 µs |
| Sign: source on the left gives positive ITD | **Yes at every heading.** Smallest left reading +82 µs, largest right reading −82 µs. Dead ahead and dead behind read exactly 0 | — |
| **AT5**: echo-free head table against ITD read straight from the KEMAR impulse responses at the nearest measured direction | **0.0 µs** largest difference over all 40 relative directions | within 20.8 µs |
| AT5 against an independent read of the SOFA file at its native 44.1 kHz with netCDF4 (no resampling, no pyroomacoustics lookup) | **2.7 µs** largest, 0.8 µs median | within 20.8 µs |
| AT5 with the recommended early-sound estimator (section C) on both sides | **3.3 µs** largest, 0 µs median (`c_at5_recommended.json`) | within 20.8 µs |
| AT1 for point mics (for reference) | 0.59 µs largest error against (b/c)·sin φ | within 20.8 µs |

- **The rotation call in `spike_kemar.py` is correct as written:** `Rotation3D([heading_deg], "z", degrees=True)` turns the head counter-clockwise, the same way as the heading grid, and about the head center (both ears sit there). To check that the test would catch a mistake, the same table was built with the heading negated (the head turned the wrong way). AT4 then failed by 1,641 µs and the sign check failed. So AT4 as drafted does catch this mistake.
- The relative-direction check is exact (0.0 µs, not merely under 2 µs) because pyroomacoustics picks the nearest measured direction after rotating, and the source grid turns with the head. The same relative direction therefore always uses the same measured response.
- Nearest-direction lookup is at most **2.3°** off our grid. A few KEMAR azimuths are not exactly on the 5° grid (for example 14.99° and 115.06°).
- **The standard data path works on this laptop.** `MeasuredDirectivityFile(path="mit_kemar_normal_pinna.sofa", fs=48000, interp_order=None)` downloaded the file and loaded it in 45 s the first time and 0.03 s after that. Its impulse responses are **bit-identical** to the `slab` reader's (largest difference 0.0), its directions agree to 0.16°, and its ITDs match to 0.0 µs. **Caveat:** pyroomacoustics' downloader fetches *every* SOFA file it knows, not only KEMAR: **125 MB**, mostly a 91 MB loudspeaker set we don't need. By default it also writes them into the venv's `site-packages`. Setting `PYROOMACOUSTICS_DATA_PATH` to a cache folder (as `common.py` does) keeps them out of the venv. A table builder could avoid the extra 123 MB by downloading the one 1.2 MB file itself and passing its path.

The echo-free head ITD curve (`a_rotation.json`) matches the first test: 82 µs one turn from center, a maximum of **820 µs at 108°**, and 0 at 0° and 180°. Differences between mirror angles (φ against 180° − φ) are 5–17 µs from 9° to 45°, as the first test said, but much larger near the side: **43 µs at 54°/126°, 112 µs at 81°/99°, and 227 µs at 72°/108°** (595 against 820 µs). See D below.

### B. Build time on this laptop

**Measured** (single thread per process, RT60 target 0.4 s; `b_timing.json`):

| What | Per cell | 40 cells (one heading) |
|---|---|---|
| Point mics, full-length impulse responses, 1 process | 0.060 s | 2.6 s |
| Head, full-length impulse responses (~45,500 samples ≈ 0.95 s), 1 process | **5.4 s** (4.8–7.8) | 218 s |
| Head, 2 processes | 6.4 s each, **1.7×** the throughput of 1 | 128 s per heading |
| Head, 4 processes | 24 s each (5–53 s), **slower than 1 process** | — |
| Point mics, 4 processes | 0.062 s each, 3.1× the throughput of 1 | — |
| **Head, first 100 ms only** (echoes arriving after 100 ms dropped before the expensive step) | **0.12 s** of CPU | 4.7 s |

- **Four workers don't help the head, because of memory, not CPU.** Each head process peaks at **5.4–5.6 GB**. pyroomacoustics convolves the 558-tap ear response with every one of the ~204,000 image sources at once. Four of them need about 22 GB on an 18 GB laptop, so the machine swapped and per-cell times ranged from 5 to 53 s. Two workers fit. Point mics use 0.37 GB per process.
- **Dropping echoes after 100 ms is exact and about 46× faster.** Only ~1,900 of the 204,263 image sources arrive within 100 ms. Zeroing the others before `compute_rir` (by editing `room.visibility`) gives the same first 100 ms as the full computation: the largest difference over 120 head cells was 2.2 × 10⁻⁵ against a peak of 0.38, which is float32 rounding. For point mics the difference is exactly 0. Every ITD setting considered here reads at most the first 100 ms, so nothing is lost.
- **Measured RT60** of the simulated room (`room.measure_rt60()` on full-length responses): **0.48 s** for the head (0.46–0.51 across cells) and **0.49 s** for point mics (0.48–0.50), against the 0.4 s target. This matches the calibration test's 0.49 s.

**Estimated** (arithmetic on the measurements above):

| Full 40 × 40 set of impulse responses | Core time | Wall-clock on this laptop |
|---|---|---|
| Head, full length | 1,600 × 5.4 s ≈ **2.4 core-hours** | ≈ **85 min** with 2 workers (the most that fit in memory) |
| Head, first 100 ms | 1,600 × 0.12 s ≈ **3 core-minutes** | **49 s measured** with 4 workers |
| Point mics, full length | 1,600 × 0.06 s ≈ 1.6 core-minutes | 31 s measured with 4 workers |

The first test's estimate of 2–2.5 core-hours holds for full-length head responses. Its "15–25 minutes split across cores" does not hold on this laptop, because memory caps it at 2 workers.

**What was built and cached** (`.cache/kemar_followup/`, float32; 358 MB of responses, about 400 MB with the sweep's raw readings): the **first 100 ms of all 1,600 cells** for both receivers (`early_head.npy`, `early_points.npy`, 61 MB each), plus full-length responses for head headings 0, 10 and 20 and point-mic headings 0, 5, 15, 25 and 35. A full-length head set for all 40 headings would take about 85 minutes, which is over the 45-minute budget, so it was **not built**. It is also not needed for an ITD table.

Reading cost: one reading with the recommended estimator (convolve one burst + one short GCC-PHAT) took a median of **0.35 ms** (measured, 400 readings, laptop busy), so K = 200 readings for 1,600 cells is about **2 core-minutes** (estimate). A complete head table for one room is therefore about 5 core-minutes, or 2 minutes of wall-clock on 4 workers.

### C. The early-sound estimator

#### C1. Where the direct sound lands (`c_arrival.json`)

Measured on the echo-free responses at heading 0, all 40 directions, for each ear: the first sample that reaches 10% of that ear's peak ("onset") and the peak itself. Times are counted from emission (sample 0). Geometric travel from the source to the head center is 1.75 m / 343 m/s = 5.10 ms = **244.9 samples**.

| Receiver | Near-ear onset | Near-ear peak | Far-ear peak | Fixed delay on top of geometric travel |
|---|---|---|---|---|
| Point mics | samples 268–284 | 272–285 | 285–297 | **40 samples (0.83 ms)**: pyroomacoustics centers an 81-tap fractional-delay filter on each arrival. A source dead ahead peaks at sample 285 = 244.9 + 40. |
| Head | samples **316–329** | 320–343 | 338–368 | **about 71–84 samples (1.5–1.75 ms)**: the same 40 samples, plus 31–44 samples of silence at the start of the MIT KEMAR recordings themselves (their own onsets are at samples 32–44 of the 48 kHz copy). |

- The first spike's "400-sample offset" was a guess, and too large by about 320 samples (6.7 ms): the real fixed delay is 71–84 samples. Its 10 ms "onset window" ran from emission to sample 880, so it actually held 6.6 ms of silence and about 11.7 ms of sound.
- The window placed "from the known emission time" in this spike starts at sample **314** for the head and **270** for point mics, which is 2 samples before the earliest onset over all directions.
- **The first echo arrives 2.6–3.6 ms after the direct sound** (3.56 ms for the floor bounce, which comes first for most directions; 2.6 ms is the nearest wall for sources close to it). Only the first ~3 ms after arrival are truly echo-free.

#### C2. The window sweep

Every cell of the RT60 0.4 s room (all 40 headings × 40 sources = 1,600 cells), **20 fresh bursts per cell**, both receivers. Each reading is scored against the **echo-free reading of the same estimator setting** at the same relative direction (median of 20 echo-free bursts). This is the comparison AT6 asks for. Columns:

- **Median error**: median |reading − echo-free value| over all 32,000 readings.
- **> 1 sample / > 100 µs**: fraction of readings off by more than 20.8 µs / 100 µs.
- **Wrong side**: fraction of readings with the opposite sign (cells whose echo-free value is more than 1 sample from zero).
- **Scatter**: median over cells of the burst-to-burst standard deviation.
- **Cells within 1 sample (AT6)**: fraction of cells whose median reading is within 20.8 µs of the echo-free value. Target ≥ 95%.
- **Cells wrong side**: number of cells whose median is on the wrong side by more than 1 sample. Target 0.
- **Echo-free room: > 1 sample**: how often the same setting misses in the room with *no* echoes, against its own median. This is the estimator's own failure rate, separate from reverb.

Placement: *known time* = from emission + geometric travel (simulation only). *Detected* = from an onset found in the signals: the first sample where the combined short-time level of both ears (RMS over 0.5 ms) reaches 10% of its maximum in the recording, minus 0.5 ms of pre-roll. Thresholds of 25% and 50% were also run.

**Head, plain GCC-PHAT (hard cut, all frequencies), lag ±1 ms**

| Setting | Median error (µs) | > 1 sample | > 100 µs | Wrong side | Scatter (µs) | Cells within 1 sample (AT6) | Cells wrong side | Echo-free room: > 1 sample |
|---|---|---|---|---|---|---|---|---|
| full 100 ms from emission | 45.6 | 53.5% | 39.4% | 17.2% | 138.6 | **46.1%** | 105 | 0.0% |
| known time, 1 ms | 32.6 | 55.4% | 29.0% | 20.7% | 149.5 | **67.3%** | 0 | 53.1% |
| known time, 2 ms | 4.6 | 34.6% | 26.2% | 10.8% | 174.5 | **76.4%** | 0 | 32.5% |
| known time, 3 ms | 2.6 | 20.1% | 13.2% | 4.8% | 71.4 | **89.9%** | 0 | 18.4% |
| known time, 5 ms | 2.0 | 12.6% | 8.2% | 3.0% | 3.8 | **92.8%** | 0 | 9.6% |
| known time, 8 ms | 2.0 | 12.7% | 8.2% | 3.2% | 3.4 | **90.6%** | 0 | 3.8% |
| known time, 10 ms | 2.0 | 13.8% | 9.3% | 3.8% | 3.6 | **89.9%** | 0 | 2.0% |
| known time, 15 ms | 2.6 | 21.5% | 15.7% | 7.6% | 29.6 | **84.4%** | 3 | 0.9% |
| known time, 20 ms | 4.6 | 32.5% | 24.9% | 12.9% | 151.2 | **73.6%** | 24 | 0.9% |
| known time, 30 ms | 13.0 | 47.8% | 38.5% | 20.4% | 163.4 | **50.0%** | 66 | 0.0% |
| known time, 50 ms | 64.5 | 55.8% | 45.4% | 23.4% | 152.2 | **38.2%** | 116 | 0.0% |
| detected, 1 ms | 26.0 | 54.4% | 24.7% | 22.2% | 123.1 | **68.8%** | 34 | 54.0% |
| detected, 2 ms | 7.2 | 41.2% | 31.0% | 11.4% | 181.8 | **64.6%** | 0 | 37.6% |
| detected, 3 ms | 2.6 | 21.1% | 15.1% | 5.7% | 89.7 | **88.6%** | 0 | 20.4% |
| detected, 5 ms | 2.0 | 14.7% | 8.2% | 3.1% | 3.8 | **91.6%** | 0 | 11.8% |
| detected, 8 ms | 1.3 | 12.7% | 8.2% | 3.2% | 3.5 | **90.2%** | 0 | 3.1% |
| detected, 10 ms | 2.0 | 13.6% | 9.1% | 3.7% | 3.5 | **90.2%** | 0 | 2.8% |
| detected, 15 ms | 2.6 | 21.0% | 15.2% | 7.4% | 25.1 | **84.8%** | 3 | 0.9% |
| detected, 20 ms | 3.9 | 32.0% | 24.3% | 12.7% | 142.3 | **73.6%** | 16 | 0.5% |
| detected, 30 ms | 11.7 | 47.7% | 38.5% | 20.4% | 164.9 | **49.8%** | 61 | 0.1% |
| detected, 50 ms | 63.8 | 56.2% | 45.5% | 23.2% | 150.9 | **38.4%** | 110 | 0.0% |

**Point mics, plain GCC-PHAT (hard cut, all frequencies), lag ±b/c** (rows not shown are all 0.0% / 100%)

| Setting | Median error (µs) | > 1 sample | > 100 µs | Wrong side | Scatter (µs) | Cells within 1 sample (AT6) | Cells wrong side | Echo-free room: > 1 sample |
|---|---|---|---|---|---|---|---|---|
| full 100 ms from emission | 1.3 | 0.0% | 0.0% | 0.0% | 0.5 | **100.0%** | 0 | 0.0% |
| known time, 1 ms | 0.7 | 0.8% | 0.8% | 0.3% | 1.2 | **100.0%** | 0 | 0.8% |
| known time, 3 ms | 0.0 | 0.0% | 0.0% | 0.0% | 0.5 | **100.0%** | 0 | 0.0% |
| known time, 5 ms | 0.0 | 0.0% | 0.0% | 0.0% | 0.5 | **100.0%** | 0 | 0.0% |
| known time, 10 ms | 0.0 | 0.0% | 0.0% | 0.0% | 0.5 | **100.0%** | 0 | 0.0% |
| known time, 50 ms | 0.0 | 0.0% | 0.0% | 0.0% | 0.6 | **100.0%** | 0 | 0.0% |
| detected, 1 ms | 5.2 | 44.2% | 31.1% | 3.1% | 118.8 | **62.9%** | 0 | 44.1% |
| detected, 2 ms | 0.0 | 0.0% | 0.0% | 0.0% | 0.6 | **100.0%** | 0 | 0.0% |
| detected, 5 ms | 0.0 | 0.0% | 0.0% | 0.0% | 0.5 | **100.0%** | 0 | 0.0% |
| detected, 10 ms | 0.0 | 0.0% | 0.0% | 0.0% | 0.5 | **100.0%** | 0 | 0.0% |
| detected, 50 ms | 0.0 | 0.0% | 0.0% | 0.0% | 0.6 | **100.0%** | 0 | 0.0% |

![Readings off by more than 1 sample vs. window length](fig_window_sweep.png)

*Head (left) and point mics (right). Plain GCC-PHAT has no window length that works for the head. With the taper and the 200 Hz–8 kHz band (green), 3–15 ms works. Squares: the full 100 ms window from emission.*

**What the plain sweep shows:**

- **The full 100 ms window fails badly with the head** (39% of readings off by > 100 µs, 17% on the wrong side, 105 cells whose median is on the wrong side). This confirms the first test's 43%. It is fine for point mics (0 outliers).
- **No plain window length passes AT6 for the head.** The best is 5 ms, at 91.6–92.8% of cells, with 13–15% of readings off by more than 1 sample and 3% on the wrong side. Very short windows (1–3 ms) fail **even with no echoes at all**: in the echo-free room a 3 ms window misses by more than 1 sample 18% of the time. Windows of 15 ms and longer let the echoes back in.
- Detected and known placement give nearly the same results (the curves in the figure overlap), so placement is not the problem.

#### C3. Why plain short windows fail with the head, and the fix (`c_explore_variants.py`, then the full sweep)

Two standard changes to GCC-PHAT fix it. Each is about one line in the ITD function.

1. **Fade the window in and out (Hann taper)** instead of cutting it hard. With a hard cut, the window edges slice the two ears' signals at different points of the sound, which adds a spurious correlation that matters in a short window. On its own, the taper cuts misses (> 1 sample) at 5 ms from 12.6% to 4.5% and already passes AT6 (99.8% of cells). But AT6 looks at each cell's *median*, and the agent gets individual readings drawn at random, so a 4% chance that a reading is off by more than 1 sample (1.5–1.9% off by > 100 µs) still matters.
2. **Use only 200 Hz–8 kHz.** PHAT gives every frequency equal weight, including frequencies where one ear has almost no direct sound. Above ~8 kHz the head shadow leaves the far ear very weak, and the ear's notches make its phase erratic. (Above 22.05 kHz the KEMAR data is empty, because it was recorded at 44.1 kHz and resampled. Removing only that band helps with a hard cut but adds little once the taper is used.) With the 8 kHz limit, misses drop to 1.0% with a hard cut and **0.2–0.3% with the taper**. ("Band-limiting has to happen in the PHAT-weighted spectrum", as the first test found: here it is done by zeroing bins outside the band after the PHAT step.)

**Head, 5 ms window, lag ±1 ms: placement × taper × band**

| Setting | Median error (µs) | > 1 sample | > 100 µs | Wrong side | Scatter (µs) | Cells within 1 sample (AT6) | Cells wrong side | Echo-free room: > 1 sample |
|---|---|---|---|---|---|---|---|---|
| known, 5 ms, hard, all | 2.0 | 12.6% | 8.2% | 3.0% | 3.8 | **92.8%** | 0 | 9.6% |
| known, 5 ms, hann, all | 0.0 | 4.5% | 1.9% | 0.0% | 0.7 | **99.8%** | 0 | 4.8% |
| known, 5 ms, hann, 200-20k | 0.0 | 4.4% | 1.5% | 0.0% | 0.6 | **99.2%** | 0 | 5.4% |
| known, 5 ms, hard, 200-8k | 2.6 | 1.0% | 0.4% | 0.0% | 3.6 | **100.0%** | 0 | 0.5% |
| known, 5 ms, hann, 200-8k | 1.3 | 0.3% | 0.1% | 0.0% | 1.7 | **100.0%** | 0 | 0.2% |
| det0.1, 5 ms, hard, all | 2.0 | 14.7% | 8.2% | 3.1% | 3.8 | **91.6%** | 0 | 11.8% |
| det0.1, 5 ms, hann, all | 0.0 | 3.7% | 1.5% | 0.0% | 0.7 | **99.9%** | 0 | 3.6% |
| det0.1, 5 ms, hann, 200-20k | 0.0 | 4.1% | 1.4% | 0.0% | 0.6 | **99.6%** | 0 | 4.5% |
| det0.1, 5 ms, hard, 200-8k | 2.6 | 1.0% | 0.4% | 0.0% | 3.7 | **100.0%** | 0 | 0.4% |
| det0.1, 5 ms, hann, 200-8k | 1.3 | 0.2% | 0.1% | 0.0% | 1.6 | **100.0%** | 0 | 0.2% |
| det0.25, 5 ms, hard, all | 2.0 | 13.8% | 9.1% | 2.8% | 3.7 | **91.2%** | 0 | 10.1% |
| det0.25, 5 ms, hann, all | 0.0 | 5.7% | 2.4% | 0.0% | 0.9 | **99.4%** | 0 | 4.5% |
| det0.25, 5 ms, hann, 200-20k | 0.0 | 5.8% | 1.7% | 0.0% | 0.9 | **98.6%** | 0 | 6.4% |
| det0.25, 5 ms, hard, 200-8k | 3.3 | 1.3% | 0.4% | 0.0% | 4.0 | **100.0%** | 0 | 0.2% |
| det0.25, 5 ms, hann, 200-8k | 1.3 | 0.6% | 0.1% | 0.0% | 2.8 | **100.0%** | 0 | 0.2% |
| det0.5, 5 ms, hard, all | 3.9 | 31.6% | 20.1% | 8.4% | 139.3 | **77.9%** | 0 | 9.1% |
| det0.5, 5 ms, hann, all | 2.6 | 28.4% | 14.3% | 3.1% | 83.1 | **85.7%** | 0 | 3.9% |
| det0.5, 5 ms, hann, 200-20k | 2.6 | 27.7% | 13.6% | 3.2% | 78.2 | **86.1%** | 0 | 4.8% |
| det0.5, 5 ms, hard, 200-8k | 7.8 | 21.2% | 7.6% | 2.2% | 29.1 | **95.8%** | 0 | 0.4% |
| det0.5, 5 ms, hann, 200-8k | 9.1 | 26.9% | 10.9% | 3.4% | 89.6 | **94.2%** | 0 | 0.1% |

**The recommended setting (Hann, 200 Hz–8 kHz, detected onset at 10%) by window length.** Point mics with a ±1 ms lag limit give the same numbers as with ±b/c in every row (largest difference 0.1 µs of scatter), so those rows are omitted.

| Setting | Median error (µs) | > 1 sample | > 100 µs | Wrong side | Scatter (µs) | Cells within 1 sample (AT6) | Cells wrong side | Echo-free room: > 1 sample |
|---|---|---|---|---|---|---|---|---|
| head ±1000, 2 ms | 3.3 | 18.3% | 16.1% | 4.2% | 7.0 | **87.7%** | 0 | 15.5% |
| head ±1000, 3 ms | 1.3 | 4.5% | 2.9% | 1.1% | 2.8 | **97.3%** | 0 | 4.1% |
| head ±1000, 5 ms | 1.3 | 0.2% | 0.1% | 0.0% | 1.6 | **100.0%** | 0 | 0.2% |
| head ±1000, 8 ms | 3.3 | 1.1% | 0.3% | 0.0% | 4.1 | **100.0%** | 0 | 0.0% |
| head ±1000, 10 ms | 3.9 | 2.3% | 0.7% | 0.0% | 4.6 | **100.0%** | 0 | 0.0% |
| head ±1000, 15 ms | 6.5 | 7.3% | 1.9% | 0.0% | 6.3 | **98.3%** | 0 | 0.0% |
| head ±1000, 20 ms | 7.2 | 11.2% | 2.9% | 0.0% | 6.7 | **95.4%** | 0 | 0.0% |
| head ±1000, full 100 ms (Hann, band) | 18.2 | 44.6% | 17.9% | 3.9% | 19.1 | **61.6%** | 32 | 0.0% |
| points ±524, 2 ms | 1.3 | 1.1% | 1.1% | 0.9% | 1.8 | **100.0%** | 0 | 1.5% |
| points ±524, 3 ms | 0.7 | 0.0% | 0.0% | 0.0% | 1.0 | **100.0%** | 0 | 0.0% |
| points ±524, 5 ms | 0.0 | 0.0% | 0.0% | 0.0% | 0.7 | **100.0%** | 0 | 0.0% |
| points ±524, 8 ms | 1.3 | 0.0% | 0.0% | 0.0% | 2.4 | **100.0%** | 0 | 0.0% |
| points ±524, 10 ms | 2.6 | 0.1% | 0.0% | 0.0% | 2.7 | **100.0%** | 0 | 0.0% |
| points ±524, 15 ms | 2.6 | 0.1% | 0.0% | 0.0% | 2.8 | **100.0%** | 0 | 0.0% |
| points ±524, 20 ms | 2.6 | 0.0% | 0.0% | 0.0% | 2.8 | **100.0%** | 0 | 0.0% |
| points ±524, full 100 ms (Hann, band) | 5.2 | 4.3% | 1.2% | 0.1% | 3.4 | **97.2%** | 0 | 0.0% |

**The recommended setting is robust:** with the taper and band, at least 97% of cells pass AT6 at every window length from 3 to 15 ms (95.4% at 20 ms), and 100% at 5 ms from the known-time placement and from detection thresholds of 10% and 25%. 5 ms sits in the middle of that range. All 40 headings were swept, so this already covers the room's asymmetry: cells with the same relative direction but different headings have different echoes.

**One consequence:** with the 200 Hz–8 kHz band, the head's echo-free ITD curve is not the broadband curve of section A. A head's ITD is larger at low frequencies, so values shift by up to 51 µs (median 10 µs). The maximum is **770 µs at 108°** instead of 820 µs, and one turn from center is **86 µs** instead of 82 µs. The reference for AT5 and AT6 must therefore be computed with the same estimator. AT5 passes that way (3.3 µs largest difference against the raw KEMAR data read with the same estimator). For point mics the band changes nothing that matters (the echo-free value moves by at most 1.3 µs, so AT1 still holds).

#### C4. The onset detector

| Detector (noise-free) | Window start minus true direct-sound onset | Starts more than 1 ms late | Starts more than 1 ms early |
|---|---|---|---|
| Head, 10% of maximum | median -12 samples (-0.25 ms) | 0.0% | 0.0% |
| Head, 25% of maximum | median +6 samples (+0.12 ms) | 7.3% | 0.0% |
| Head, 50% of maximum | median +212 samples (+4.42 ms) | 88.4% | 0.0% |
| Point mics, 10% of maximum | median -19 samples (-0.40 ms) | 0.0% | 0.0% |
| Point mics, 25% of maximum | median -7 samples (-0.15 ms) | 0.0% | 0.0% |
| Point mics, 50% of maximum | median +174 samples (+3.62 ms) | 85.2% | 0.0% |

- **10% of maximum is the right threshold.** It starts the window a fraction of a millisecond before the direct sound and is never more than 1 ms off. At 50% the detector usually misses the direct sound (median 4.4 ms late for the head, 3.6 ms for point mics), because the room's echoes build up during the 50 ms burst and the maximum level comes from the reverberant sound, not the direct sound. 25% is late by more than 1 ms in 7% of head readings.
- **The detector has to look at both ears together.** A first version took "the first sample where *either* ear reaches 10% of *its own* maximum", as the brief suggested. With no mic noise it worked as well as the final one. With 20 dB mic noise it **failed for the head**: about half of all readings were off by more than 1 sample. For sources to the side, the shadowed far ear is so quiet that its noise alone crosses 10% of its own maximum, so the window started in pure noise. Measuring the combined level of both ears against one shared maximum fixes this (table below). The reverberant room hid the problem in the noise-free runs, because echoes raise the far ear's maximum.

**Mic-noise check** (20 dB SNR, independent white noise on each ear, 4 headings × 40 sources × 20 bursts):

| Setting | Median error (µs) | > 1 sample | > 100 µs | Wrong side | Scatter (µs) | Cells within 1 sample (AT6) | Cells wrong side | Echo-free room: > 1 sample |
|---|---|---|---|---|---|---|---|---|
| head: full, 100 ms, hard, all (combined detector) | 11.7 | 44.8% | 21.8% | 4.9% | 46.0 | **60.6%** | 3 | 0.9% |
| head: known, 5 ms, hann, 200-8k (combined detector) | 3.9 | 4.1% | 1.1% | 0.2% | 5.3 | **100.0%** | 0 | 1.5% |
| head: det0.1, 5 ms, hann, 200-8k (combined detector) | 3.9 | 4.0% | 1.1% | 0.1% | 5.2 | **100.0%** | 0 | 1.5% |
| head: det0.25, 5 ms, hann, 200-8k (combined detector) | 3.9 | 4.5% | 1.2% | 0.3% | 6.2 | **100.0%** | 0 | 1.4% |
| head: det0.1, 5 ms, hard, all (combined detector) | 3.9 | 12.7% | 4.4% | 1.2% | 7.8 | **95.6%** | 0 | 8.4% |
| head: det0.1, 5 ms, hann, 200-8k (per-channel detector) | 10.4 | 47.6% | 44.8% | 13.9% | 6.0 | **52.5%** | 20 | 50.2% |
| points: full, 100 ms, hard, all (combined detector) | 1.3 | 0.0% | 0.0% | 0.0% | 0.5 | **100.0%** | 0 | 0.0% |
| points: known, 5 ms, hann, 200-8k (combined detector) | 1.3 | 0.0% | 0.0% | 0.0% | 1.7 | **100.0%** | 0 | 0.0% |
| points: det0.1, 5 ms, hann, 200-8k (combined detector) | 1.3 | 0.0% | 0.0% | 0.0% | 1.7 | **100.0%** | 0 | 0.0% |
| points: det0.25, 5 ms, hann, 200-8k (combined detector) | 1.3 | 0.0% | 0.0% | 0.0% | 1.7 | **100.0%** | 0 | 0.0% |
| points: det0.1, 5 ms, hard, all (combined detector) | 0.0 | 0.0% | 0.0% | 0.0% | 0.6 | **100.0%** | 0 | 0.0% |
| points: det0.1, 5 ms, hann, 200-8k (per-channel detector) | 1.3 | 0.0% | 0.0% | 0.0% | 1.6 | **100.0%** | 0 | 0.0% |

With mic noise, the detected placement with the combined detector performs as well as the known-time placement. Noise raises the head's scatter from 1.6 to 5.2 µs and its misses (> 1 sample) from 0.2% to 4%, but every cell's median stays within 1 sample. Point mics are unaffected. Real hardware would also need a threshold set above the noise floor. That was not tested.

### Recommended estimator

| Item | Setting |
|---|---|
| Window placement | Detected onset: the first sample where the combined short-time level of both ears (RMS over the last 0.5 ms, root-sum-square of the two ears) reaches **10% of its maximum** in the recording, then step back **0.5 ms** |
| Window length | **5 ms** (anything from 3 to 15 ms passes AT6 in this room) |
| Taper | **Hann** over the 5 ms window |
| Frequencies used | **200 Hz–8 kHz**: zero the PHAT-weighted cross-spectrum outside this band before the inverse FFT |
| Lag limit | **±1 ms** |
| Peak, upsampling | Largest positive peak, 16× upsampling (as now) |

**With this setting, AT6 passes for every cell with reverberant responses.** All 1,600 head cells (100%) and all 1,600 point-mic cells (100%) have a median within 1 sample of their echo-free value, and no cell's median is on the wrong side. Target: ≥ 95% and none. Per reading, 0.2% of head readings are off by more than 1 sample and 0.1% by more than 100 µs; none lands on the wrong side.

**One estimator can serve both receivers.** For point mics the same setting gives no reading off by more than 1 sample, median error 0.0 µs, and every cell within 1 sample, the same as the plain estimator. The lag limit makes no difference for point mics (±1 ms and ±525 µs give the same readings, because their ITD never exceeds 525 µs). The cost to point mics is a burst-to-burst scatter of 0.7 µs instead of 0.5 µs, which is invisible next to the 20 µs internal noise. The early window also pulls each point-mic cell's median closer to its echo-free value (median error 0.0 µs against 1.3 µs for the full window), so the small room-specific bias found in the calibration test mostly disappears. The calibration test identified that bias as the source of the room's faint front/back "fingerprint". The reverse does not hold: the head with the point-mic lag limit (±525 µs) fails, because its ITDs reach 770 µs.

### D. Where this contradicts the spec or the first head test

| Where | What it says | What this test found |
|---|---|---|
| spec §4.12 "Front/back hint in ITD"; first test finding 3 | Mirror angles differ by 10–20 µs | True from 9° to 45° (5–17 µs). **Near the side the difference is much larger: 43 µs at 54°/126°, 112 µs at 81°/99°, 227 µs at 72°/108°** (broadband echo-free table; 188 µs at 72°/108° with the recommended estimator). Differences that large are many times σ = 20 µs, so near the side one ITD reading should usually tell front from back (an inference from the curve; no classifier was run here). This could change H2, because an agent with a head may not need to turn for sources near the side. The first test's 71% single-reading figure is an average over all mirror pairs. |
| spec §4.12 "Analysis window"; first test finding 4 | Only the first few ms after arrival; "the first ~10 ms recovers accurate ITD (spread 1–3 µs)" | The direction is right, but the plain estimator is not enough. With a hard-cut 10 ms window, **9% of head readings are off by more than 100 µs and only 90% of cells pass AT6**. The first test looked at 3 angles at one heading. It needs the Hann taper and the 200 Hz–8 kHz band (section C3). Its "10 ms" window was in fact ~11.7 ms of sound after 6.6 ms of silence (C1). |
| spec §4.12 "Table build time"; first test finding 2 | About 2–2.5 core-hours per room (estimate); "15–25 minutes split across cores"; about 120× slower than point mics | 2.4 core-hours is right **for full-length responses**, but memory (5.5 GB per process) caps this laptop at 2 workers, so it is ~85 minutes of wall-clock, not 15–25. Full-length head responses are 91× slower than point mics here. **An ITD table only needs the first 100 ms**, and building only that takes about 3 core-minutes (49 s measured with 4 workers), about 2× point mics. A whole head table, readings included, is about 5 core-minutes. |
| spec §4.12 "Extra dependencies" | `python-sofa`, `netCDF4`, the KEMAR SOFA file; standard download path untested | Tested: it works and gives data identical to the `slab` workaround (`slab` is not needed). netCDF4 also needs `cftime` and `certifi`. The downloader fetches **all** of pyroomacoustics' SOFA files (125 MB) into `site-packages` unless `PYROOMACOUSTICS_DATA_PATH` is set. |
| spec §4.12 "ITD range" | Up to about 820 µs, near 108° | True for the broadband estimator. With the recommended band-limited estimator the curve peaks at **770 µs** (still at 108°). The ±1 ms lag search still covers it. One turn from center is 86 µs, so the ±40 µs center bin still works. |
| spec AT6 wording | "within 1 sample of the same cell's echo-free reading" | It should say "echo-free reading **with the same estimator**", as AT5 already does. With the head, the band-limited estimator's echo-free values differ from the broadband ones by up to 51 µs, so comparing against the wrong reference fails cells that are fine. |
| spec §4.12 "Limits of the test" | A rotating head, laptop build time, and the analysis window need a follow-up | Covered here, within the limits below. |

Not a contradiction, but a choice for the team: [acoustic_table.md](../../spec/components/acoustic_table.md) step 5.3 reads point mics over 100 ms from emission with no taper or band. That works for point mics. Adopting one estimator for both receivers would change that step and the lag limit in step 6.

The first test's measured RT60 (0.49 s), its full-window failure rate (43%; 39% here over all 1,600 cells), its ITD curve, and its `interp_order=None` advice all agree with this test.

## Limits of the test

- **One room, one source distance, one sound, one reverberation level** (white noise, 1.75 m, RT60 target 0.4 s / measured 0.48–0.49 s). The 3–15 ms working range depends on when the first echo arrives (2.6–3.6 ms here). A smaller room, or a head nearer a wall, has earlier echoes. Held-out rooms (E3) should be checked with the same script before use.
- **The recommended setting was chosen on the same data it is scored on.** The only check against overfitting is that a broad range of settings passes (3–15 ms, two placements, two thresholds). Only two upper band edges went through the full sweep (8 and 20 kHz); 12, 4, 3 and 1.5 kHz were tried at heading 0 only (`c_explore_variants.json`). 4–8 kHz looked equally good there.
- **20 bursts per cell**, not the table's 200. Rates below ~0.1% are not resolved.
- **Mic noise only at 20 dB SNR, on 4 headings.** The 10% detector threshold sits just above the noise at that level. At lower SNR a real detector would need a threshold tied to the noise floor (measured before the sound starts). That was not tested.
- **Echo-free references come from heading 0 only.** This is justified by AT4 being exact (0.0 µs): the echo-free responses depend only on the relative direction.
- **No parabola step** in GCC-PHAT (the point-mic component spec adds one). It should not change the conclusions; at 1.3 µs resolution the errors that matter are tens to hundreds of µs.
- **The 100 ms shortcut uses a pyroomacoustics internal** (`room.visibility`) and was verified only on pyroomacoustics 0.10.1 (120 head and 200 point-mic cells, float32-identical). Pin the version if it is used.
- **Timings were taken with two other agents running** (load average 4–11). Per-cell times are probably a little high. The memory figure is the process's peak resident size.
- Full-length head responses exist only for headings 0, 10 and 20. Only the first 100 ms was built for the other headings (section B).

## So what

- **Turning the head works.** The simulated head gives the right sign at every heading and turns the right way, and its echo-free readings match the measured KEMAR data almost exactly. The setup from the first test was correct; nothing needs fixing.
- **Build time is no longer a reason to avoid the head.** Simulating only the part of the sound the ITD step uses (the first 100 ms) makes a head table about **5 core-minutes per room**, roughly 2 minutes on the laptop. Simulating everything would take about 85 minutes, because memory limits the laptop to 2 workers.
- **The head needs a more careful ITD step, and one setting works for both receivers:** listen to 5 ms starting just before the sound arrives (found from the signal itself, as hardware would), fade the window in and out, ignore frequencies above 8 kHz, and allow ±1 ms. With it, a head table passes all three draft tests (AT4, AT5, AT6) in our room. Point mics lose nothing that matters, so the code can keep one ITD function (§4.11).
- **What the head still costs:** tests compare against KEMAR data read with the same estimator instead of the formula; the estimator has more settings to get right; and a head table no longer matches a bare two-mic rig.
- **Something the team should weigh for OQ21 and H2:** near the side, a head's ITD differs by up to ~200 µs between a source in front and its mirror image behind. That is many times the 20 µs noise, so with a head one reading should often settle front vs. back for side sources (inferred from the curve, not tested), and agents may learn to turn less. That is a different result, not a broken one, but it changes what H2 would be testing.
- **Measured vs. estimated:** the AT4/AT5/AT6 results, arrival times, RT60, per-cell build times, memory use, and the 100 ms shortcut's accuracy were measured. Whole-table build times and the per-room minutes are arithmetic on those measurements.

## Files

| File | What it does |
|---|---|
| `common.py` | Shared geometry, KEMAR loaders (slab and SOFA), GCC-PHAT, room builders |
| `a_rotation.py` → `a_rotation.json`, `a_echo_free_{head,points}_table_us.npy` | Part A: AT4, sign, wrong-way control, AT5 (three references), SOFA download path |
| `b_timing.py` → `b_timing.json` | Part B: full-length timing with 1/2/4 workers, measured RT60, the 100 ms build (`early`), its check (`verify`), per-reading cost (`reading`) |
| `c_arrival.py` → `c_arrival.json` | C1: where the direct sound and first echo land |
| `c_explore_variants.py` → `c_explore_variants.json` | C3 exploration: taper and band at heading 0, against the broadband and same-band references |
| `c_onset.py` | C2: the full sweep (writes readings to `.cache/kemar_followup/`, ~4 MB each) |
| `c_analyze.py` → `c_summary.json`, `c_summary_snr20.json`, `c_recommended_cells.npz` | Scores every setting; per-cell medians for the recommended setting |
| `c_summary_either.json`, `c_summary_snr20either.json` | Same scores for the first, per-channel onset detector (C4) |
| `c_at5_recommended.py` → `c_at5_recommended.json` | AT5 with the recommended estimator |
| `c_tables.py` | Prints the C tables in this file from the summaries |
| `c_figure.py` → `fig_window_sweep.png` | The figure in C2 |
| `requirements.txt` | Versions used |

Cache (`.cache/kemar_followup/`, gitignored, ~400 MB): `early_head.npy`, `early_points.npy` (first 100 ms, all 1,600 cells, float32, shape 40 × 40 × 2 × 4800, indexed [heading][source][left/right][sample]); `full_*_hNN.npy` (full-length responses); `c_readings_*.npz` (raw sweep readings); `sofa/` (the pyroomacoustics download).
