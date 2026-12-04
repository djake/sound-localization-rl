# Spike: do the homework findings hold on a simulated room?

Throwaway recheck (2026-11-17), not project code. It reruns the hand-written rules from [Homework 3](../hw3_formula/FINDINGS.md) against a real pyroomacoustics lookup table, built by following the draft component files in `spec/components/` as written. It also reports where those files were unclear or wrong. That list is at the end and is as useful as the numbers.

**The question.** Two things in the spec rest only on the formula-only homework test:

1. **The ×10 declaration reward.** The declaration reward became 1000 × (1 − error/π), step cost 1, because under the old 100 listening never paid.
2. **The front–back check rarely matters.** It mattered only when the source starts directly behind, 1 start in 40 (OQ18).

Do both still hold when the readings come from a simulated room?

**Short answer.** Yes, both hold, and the room changes nothing these rules can detect. Formula and R0 room agree to within 0.4 points of return in every cell tested. Two refinements:

- The "directly behind only" finding holds only up to σ = 20 µs. From σ = 40 µs up, the starts next to directly behind account for a growing share of the check's value.
- At σ = 160 µs only the rules that listen run into the 50-action limit. The ones that never listen don't.

## Reproduce

From the repo root. About 12 minutes in total with 3 workers.

```
.venv/bin/python spikes/room_recheck/build_table.py spikes/room_recheck/configs/r0__white50__points.toml --out .cache/room_recheck --jobs 3        # ~3 min
.venv/bin/python spikes/room_recheck/build_table.py spikes/room_recheck/configs/anechoic__white50__points.toml --out .cache/room_recheck --jobs 3  # ~2 min
.venv/bin/python spikes/room_recheck/check.py                                  # acceptance checks + speed, ~3 min -> results/checks.json
.venv/bin/python spikes/room_recheck/run_experiment.py --per-direction 1000 --jobs 3   # ~1 min -> results/episodes.npz
.venv/bin/python spikes/room_recheck/analyze.py                                # -> results/summary.json, results/tables.md, fig_completion_by_direction.png
```

Versions: Python 3.12.11, numpy 2.5.4, scipy 1.18.1, pyroomacoustics 0.10.1, matplotlib 3.11.2. No packages were installed. Machine: Apple M3 Pro (5 performance + 6 efficiency cores), shared with two other agents during the run, so all timings are upper bounds.

## What was built

All code is in `spikes/room_recheck/` and imports nothing from `sim/`, other spikes, or the homework.

| File | What it is | Spec it follows |
|---|---|---|
| `soundloc/grid.py`, `soundloc/seeding.py` | Grid helpers; the episode-draw recipe copied exactly | `grid_and_seeding.md` |
| `soundloc/itd.py` | GCC-PHAT with 16× upsampling plus a parabola, largest positive peak; `formula_itd_us` | `acoustic_table.md` §1 |
| `soundloc/table_builder.py`, `soundloc/table.py` | Table builder (seed per cell, one worker task per heading) and loader with the table front end | `acoustic_table.md` §2–3, `interfaces.md` §3 |
| `soundloc/config.py`, `configs/*.toml` | TOML loader that rejects unknown or missing keys and returns a read-only object | `interfaces.md` §2 |
| `soundloc/env.py` | Environment with the table and formula front ends | `environment.md` |
| `rules.py` | The hand-written rules, defined below | spec.md §4.9 |
| `run_experiment.py`, `analyze.py`, `check.py` | Experiment, analysis, acceptance checks | |

**Setup** (all spec defaults):

- Room: 6 × 5 × 3 m, head at (2.6, 2.2, 1.2) m.
- Receiver: point mics, b = 0.18 m.
- Source: 1.75 m away, 50 ms white-noise bursts at 48 kHz, 100 ms analysis window, lag search ±b/c, no mic noise.
- Tables: 40 × 40 cells, K = 200 readings per cell, build seed 138.
- Rooms: two tables. R0 has an RT60 target of 0.4 s. The echo-free one has `max_order = 0`.
- Environment: step limit 50, step cost 1.

## Hand-written rules, exactly as run

A reading is **centered** when |value| ≤ 40 µs, edges included. "Turn toward the reading" means: value > 0, turn left (code 0); value < 0, turn right (code 1).

| Rule | Definition and tie-breaks |
|---|---|
| Random | Uniform over the 4 actions, drawn from `agent_rng(7)`. |
| Declare at once | Declares on the first action. |
| Oracle | Reads the hidden state. Declares when facing the source, otherwise turns the short way. If the source is directly behind, it turns left. |
| No memory | Centered: declare. Otherwise turn toward the reading. |
| Check (k = 1) | As no memory, but it never declares before it has turned at least once. A centered reading before the first turn makes it turn toward the reading's sign, and **left when the reading is exactly 0**. Any turn counts as "turned", including that one. |
| Check + k readings (k = 2, 4) | When a reading looks centered, it collects readings until it holds k of them. **The centered reading counts as the first**, so it makes k − 1 listens, always all of them, with no early stop. It then uses their mean: centered and already turned, declare; centered and not yet turned, turn toward the mean's sign (left at 0); not centered, turn toward the mean. Then it starts afresh. It gathers **every** time a reading looks centered, including before its first turn. |
| Check + k, variant (sensitivity only) | As check + k, but before the first turn a centered reading leads straight to a turn, with no gathering. It differs from the main version by at most 1.3 points (table T1 in `results/tables.md`). |

**Experiment design:**

- Split `"test"` with eval seed 20261116 (the example run config's `eval_seed`).
- The spec's balanced start rule: episode i starts with the source i mod 40 steps to the left, and the heading comes from the seeded draw.
- 1,000 episodes per starting direction, so 40,000 per cell. Doubled from the suggested 500 because the run took only 60 s.
- Grid: 3 front ends × 6 values of σ × 9 rules.
- Every rule, front end and noise level sees the same episode draws (same starts, same u and z). Differences between them are therefore *paired*, and their standard errors (SE) are computed on the per-episode differences.
- Returns for both rewards are recomputed from each episode's (error, number of actions). `run_experiment.py` asserts that the 1000 version equals what the environment paid, and `check.py` does the same for 100.

## Acceptance checks (all pass; `results/checks.json`)

| Test | Measured |
|---|---|
| AT1 echo-free table vs formula | Largest error **0.48 µs**, mean 0.18 µs (limit 20.8 µs; the 2 µs target is met). Spread between bursts within a cell ≤ 0.001 µs. |
| AT4 depends only on relative direction | Largest disagreement **0.0014 µs** (limit 2 µs). |
| AT6 R0 vs echo-free | **100%** of cell medians within 1 sample (limit 95%). Largest deviation **3.5 µs** (cells at ±63°, ±72°, ±108°, ±117°); RMS 1.0 µs. No cell is on the wrong side of zero. 2 of 320,000 readings are off by more than 20.8 µs. |
| AT10 known delays | Largest error 0.016 µs. |
| AT11 negative peak | An inverted copy delayed by 200 µs reads 170.2 µs, not 200. |
| AT12 repeatable builds | A small config (RT60 0.2 s, K = 8) built twice, and with 1 vs 3 workers, gives bit-identical arrays and metadata. A new seed changes 100% of readings. One build took 38 s on 1 worker. Run with 3 workers, not the spec's 4, because of the CPU cap. |
| AT13 file contract | float32 (40, 40, 200), all finite. Largest \|ITD\| is 525.39 µs against a lag limit of 524.78 µs: the parabola overshoots by 0.6 µs, inside the 1 µs allowance. Metadata complete. The loader rejects 4 broken files. |
| AT2, AT7, AT8, AT9, AT14 | Pass. AT8.6 reference values were recorded with numpy 2.5.4 in `check.py`. |
| AT15 rewards | Oracle return is exactly 1000 − (d + 1) from all 1,600 start cells, mean **989.0000**. Declaring at once averages **499.0000**. 50 listens return **−50**. One step off returns **949**. |
| AT16 readings follow actions | Pass, including `itd_us[h][s][floor(u[t]·K)]` on the R0 table. |
| AT17 noise | σ 40 noise = 2 × σ 20 noise to 6e-14 µs. It is **not bit-exact**; see spec feedback. Over 20,000 episodes at σ 20: mean −0.21 µs, SD 20.09 µs. |
| AT18 misuse | Pass. |
| AT3 (environment part) | Same seed, episode and actions give identical readings; a new seed changes the starts. The agent-side items need an agent and were not run. |

**Measured RT60 of R0: 0.490 s** for the 0.4 s target. This is the mean of `measure_rt60()` over 40 headings × 2 mics × 40 sources (range in a probe: 0.48–0.50 s). It matches the earlier spike's 0.49 s.

**Build time** (3 worker processes, machine shared):

| Table | Wall-clock, 3 workers | Single-core equivalent (sum of worker CPU time) | Of which room simulation |
|---|---|---|---|
| R0 (RT60 0.49 s) | **3.2 min** | **9.8 min** | 1.4 min |
| Echo-free | 2.2 min | 6.4 min | 0.03 min |

Both fall in the spec's 5–15 min range. Most of the time goes to the ITD function (about 0.8–1.2 ms per reading, × 320,000 readings).

**Environment speed** (table front end, one process, including the rule's own work):

- **About 470,000 steps per second** (42,000 episodes per second) with the check rule at σ 20.
- 1.16 million steps per second for the environment alone (episodes of 50 listens).
- A reset costs 12 µs, mostly the per-episode random-stream setup.

So the environment will not be the bottleneck in training.

## Findings

Measured numbers first, then what I infer from them, labelled as such. Full tables, including every rule × front end × σ, are in [`results/tables.md`](results/tables.md). Per-cell numbers, including completion and listens for each starting direction, are in `results/summary.json`.

Terms:

- **Return** is the episode's total reward.
- **Completion** means declaring within one 9° step of the source.
- **σ** is the internal noise added to each reading.
- **SE** is the standard error of a mean. A difference of 2–3 SE or more is unlikely to be chance.

### Q1. Does the formula front end reproduce the homework? Yes, with two small exceptions.

| σ (µs) | No memory (homework / here) | Check | Check + 2 | Check + 4 |
|---|---|---|---|---|
| 20 | 962.9 / 963.8 | 987.2 / 987.4 | 987.8 / 987.7 | 985.7 / 985.7 |
| 40 | 952.1 / 953.7 | 971.8 / **974.8** | 981.1 / 982.0 | 982.9 / 983.1 |
| 80 | 928.1 / 927.5 | 944.3 / 944.4 | 959.3 / 958.3 | 954.1 / 952.4 |
| 160 | 874.3 / 874.8 | 888.7 / 889.8 | 821.6 / **813.8** | 753.5 / **737.4** |

Reward 1000. The oracle is 989.0 here. Under reward 100, all 13 homework cells match to within 1.2 points of return and 0.6 points of completion (table T1).

- **Most cells agree within about 1 point.** That is within what chance allows: our SEs are 0.1–2 points, and the homework's 20,000 episodes give SEs about 1.4 times larger.
- **Check at σ 40 is 3.0 points higher here.** That is about 2.7 combined SE, so it is borderline.
- **Check + k at σ 160 is 8 and 16 points lower here** (about 3 and 5 combined SE).
- *Inference:* the σ 160 gap is a rule detail. At σ 160 these rules gather readings many times per episode, so any difference in how a gather is triggered, counted or restarted compounds. Candidates are: whether the triggering reading counts toward the k, what happens after a non-centered mean, and whether gathering resets after a turn. I was not allowed to read the homework code, so I could not pin it down. At σ ≤ 80 the details don't matter. The variant row shows a different gathering choice moves results by at most 1.3 points.

### Q2. Do the findings hold on the simulated room? Yes. The room is invisible to these rules.

- **Formula vs R0, return at reward 1000.** The paired difference, R0 minus formula, is **at most 0.4 points** in all 24 (rule, σ) cells for no memory, check, check + 2 and check + 4. 23 of them are within 0.3 points, and the largest is +0.4 ± 0.7.
- **Completion** differs by at most 0.1 percentage points.
- **Echo-free table vs formula:** the same to within 0.2 points.
- **Completion by starting direction** is the same on formula and room to within 1–2 percentage points (table T5).
- *Why:* the room shifts each cell's readings by a fixed offset of only 1.0 µs RMS (largest 3.9 µs), plus 0.3 µs of scatter between bursts. The rules act on readings through a ±40 µs threshold, and the grid's ITD values sit at 0, 82, 162, 238, 309 … µs. The nearest reading to an edge is still 8.8 µs from ±40 and 19 µs from ±260.

### Q3. Does listening pay? Not under reward 100. Under reward 1000, yes at σ 40 and 80.

Check + 2 readings minus check, paired difference ± SE, **R0 table**:

| σ (µs) | Reward 100 | Reward 1000 | Completion: check → check + 2 |
|---|---|---|---|
| 0 | −1.05 (always: just the cost of 1.05 listens) | −1.04 | 100% → 100% |
| 10 | −1.05 | −1.04 | 100% → 100% |
| 20 | −0.96 ± 0.01 | **+0.28 ± 0.12** (≈ 2 SE, tiny) | 99.9% → 100% |
| 40 | −0.92 ± 0.03 | **+7.1 ± 0.3** (22 SE) | 99.5% → 99.9% |
| 80 | −2.91 ± 0.06 | **+14.0 ± 0.6** (23 SE) | 92.0% → 98.4% |
| 160 | −19.6 ± 0.2 | **−76.1 ± 1.7** | 68.1% → 77.2% |

- **Reward 100.** Extra readings raise completion but **lower return at every σ**, by 35 to 960 SE. The homework finding holds exactly.
- **Reward 1000.** One extra reading **pays at σ 40 (+7) and σ 80 (+14)**, makes essentially no difference at σ ≤ 20, and loses badly at σ 160.
- **Check + 4** is +8.2 at σ 40, +7.8 at σ 80, −1.8 at σ 20, and −152 at σ 160.
- The spec's "+9 and +15" (§4.6) becomes **+7 and +14** here. The 2-point drop at σ 40 comes from the check scoring higher here (Q1), not from the room.
- *Inference for the reward decision:* the case for ×10 is unchanged by the room. Under 100, a learning agent that maximizes return should learn not to listen, and H3 would have nothing to test. Under 1000 the "listen more as noise grows" pattern exists between σ 20 and 80.
- **At the spec's evaluation size** (1,000 episodes, paired), the SE of the +7 gap is about 2 points (3.5 SE), so it is detectable. The +0.3 at σ 20 is not.

### Q4. How often does the front–back check matter? Only directly behind at σ ≤ 20; the starts next to it join in from σ 40.

Completion, no memory / check, R0 table, by starting direction (180° = directly behind; the figure plots every direction):

| σ (µs) | 162° | 171° | **180°** | 189° | 198° | Other 35 starts (range) | All 40 |
|---|---|---|---|---|---|---|---|
| 0 | 100 / 100 | 100 / 100 | **0 / 100** | 100 / 100 | 100 / 100 | 100 / 100 | 97.5 / 100 |
| 20 | 100 / 100 | 98 / 100 | **4 / 98** | 98 / 100 | 100 / 100 | 100 / 100 | 97.5 / 99.9 |
| 40 | 100 / 100 | 85 / 98 | **27 / 86** | 84 / 98 | 100 / 100 | 99.5–100 / 99.5–100 | 97.3 / 99.5 |
| 80 | 87 / 91 | 63 / 77 | **37 / 63** | 62 / 77 | 86 / 90 | 91–99 / 91–99 (90.7–99.4) | 90.0 / 92.0 |

![Completion by starting direction](fig_completion_by_direction.png)

The value of the check is check minus no memory, return at reward 1000, ± SE. The last five columns split that total by where the source started.

| σ (µs) | Total (R0) | Formula | Homework | From directly behind | From the 4 starts next to it | From the other 35 |
|---|---|---|---|---|---|---|
| 0 | +24.4 ± 0.8 | +24.4 | – | +24.5 | 0.0 | −0.1 |
| 20 | +23.6 ± 0.8 | +23.6 | 24.3 | +22.8 | +0.8 | −0.1 |
| 40 | +21.0 ± 0.7 | +21.1 | 19.7 | +14.4 | +6.4 | +0.2 |
| 80 | +16.9 ± 0.6 | +16.9 | 16.2 | +6.8 | +9.4 | +0.6 |
| 160 | +15.1 ± 0.5 | +15.1 | 14.4 | +2.8 | +7.2 | +5.0 |

- **At σ ≤ 20 the homework finding holds exactly, in the room too.** The no-memory rule fails only when the source starts directly behind (0–4% completion there, 100% elsewhere), and 97% of the check's value comes from that one start.
- **From σ = 40 the failure spreads to the two starts either side of directly behind.** There, noise can push the first reading (about ±82 µs) into the centered band. At σ 80 the four starts next to directly behind carry more of the check's value than directly behind does (9.4 vs 6.8 points).
- **The check's value shrinks with noise:** 24 → 21 → 17 → 15 points. *Inference:* the reason is that one bit of memory ("have I turned?") stops being enough. With the source directly behind at σ 40, check completes only 86%. After one turn the source is still nearly behind (82 µs), a noisy centered reading then passes the "already turned" test, and the rule declares facing backwards.
- *Inference for OQ18:* the check is still rare and worth about 2% of return. In the room, as in the formula, it is concentrated in 1 start in 40 at the base σ of 20 µs. Reporting H2 on near-behind starts (the 5 starts within ±18° of directly behind) rather than only directly behind would capture its effect at σ ≥ 40.

### Q5. Is σ = 160 µs informative? Partly. Only the rules that listen hit the step limit.

| Rule at σ 160 (R0) | Return (1000) | Completion | Mean actions | Mean listens | Timeouts |
|---|---|---|---|---|---|
| No memory | 874.8 | 66.1% | 12.5 | 0 | **0.0%** |
| Check | 889.8 | 68.1% | 13.0 | 0 | **0.0%** |
| Check + 2 | 813.8 | 77.2% | 26.3 | 2.8 | **11.8%** |
| Check + 4 | 737.8 | 75.3% | 31.1 | 8.0 | **20.2%** |

- **The rules that never listen never time out.** Their completion (66–68%) is far from both floor and ceiling, with SEs of about 1 point. That is a measurable regime, not a wall.
- **The listening rules do run into the limit.** A mean of 2 or 4 readings still lands in the centered band by chance away from the source, so they gather, turn, gather again, and 12–20% of episodes end at 50 actions. That limit costs them more return than the better completion earns.
- *Inference:* σ 160 says little about H3 with these simple rules. It could still separate a smarter agent that averages many readings before turning. Whether a 5-bin tabular state could represent that is doubtful (OQ2). The homework's statement that "the policies dithered until the step limit" is true of the listening rules only. If the sweep needs a hard point that is not dominated by the step limit, a value around 120 µs may tell more (OQ4). This was not tested.

### Q6. Does the room add anything the agent would notice at σ = 0 or 10? No.

- **Share of readings that land in a different bin** (the 5 bins of §4.4) than the formula's value would: at σ 0, 0.001% of all readings. That is 2 readings out of 320,000, both in one cell (heading 30, source 9° left), which read 31 µs instead of 82 µs: a false "centered". At σ 10 the share is 0.024%, with no cell above 1%.
- **No grid cell's typical reading crosses ±40 or ±260 µs.** The nearest R0 reading to an edge is 8.8 µs from ±40 and 19 µs from ±260. The grid ITD values (0, 82, 162, 238, 309 µs …) all sit at least 22 µs from an edge, and the room's offsets are below 4 µs.
- **Directly behind and directly ahead both read within 3.4 µs of 0** (median 0.4 µs). The room's front–back "hint" is therefore microsecond-scale, as the calibration spike found. It is invisible to bins and to a ±40 µs threshold, and it is buried by σ ≥ 20 µs noise.
- **In returns:** at σ 0 and 10 the R0 and formula results are identical to within 0.01 points for every rule (largest difference 0.007).
- *Inference:* an agent with continuous inputs and σ = 0 could in principle memorize the µs-scale room offsets. Nothing in this setup at σ ≥ 20 can.

## Limits

- **Only the hand-written rules were run.** A learning agent might exploit what these rules ignore (the room's µs offsets at very low σ), or learn better listening at σ 160.
- **One room**, point mics, white noise. The head option (§4.12) and narrowband sounds (OQ14) are exactly the cases where the room *did* matter in other spikes, and they were not tested here.
- **Rule details are my choices.** They match the homework closely at σ ≤ 80 but not at σ 160 (Q1).
- **AT3 only in part:** the agent-side items need learning agents.
- **Timings were taken on a shared machine.** Real single-core build time may be a little lower.
- **Build-level reproducibility was checked on one machine and numpy version only** (as `interfaces.md` warns).

## So what

**For the reward decision (×10).**

- The room confirms the homework.
- Under the old reward of 100, extra listening lowers return at every noise level, in the room as on the formula.
- Under 1000, one extra reading gains about 7 points at σ 40 and 14 at σ 80, and nothing at σ ≤ 20. That is the pattern H3 needs.
- Nothing measured here argues against keeping 1000. The spec's "+9 / +15" should read "+7 / +14 on the room table".

**For the front–back question (OQ18).**

- At the base noise of 20 µs, the explicit check matters only when the source starts directly behind, worth about 24 points of 989. This is the same in the room.
- At higher noise the problem spreads to the starts next to directly behind, while the check's total value shrinks to about 17 points at σ 80.
- If H2 is reported on a subset, use the 5 starts within ±18° of directly behind rather than the single directly-behind start.

**For the setup itself.**

- The room table is built in about 3 minutes with 3 cores (about 10 core-minutes), and every acceptance check passes with wide margins.
- For these rules the R0 table and the formula give the same answers to within half a point. That is evidence for OQ20: the formula front end is a fair stand-in for fast tests and pilots with point mics and white noise.
- It is also a warning. With point mics and white noise, the room adds no difficulty that a threshold-based agent can feel. All the difficulty comes from the internal noise σ.

## Spec feedback

Places where the draft files or spec.md were unclear, wrong or incomplete, with the choice made here. **Wrong** means it fails or misleads as written.

**`acoustic_table.md`**

1. **§2 step 5.3, "counted from the moment the burst is emitted":** pyroomacoustics responses do not start at emission. Each one carries a lead of `frac_delay_length // 2` = 40 samples (0.83 ms) for its fractional-delay filter. I dropped those 40 samples, so the window starts at emission. The spec should say so. The effect here is negligible, but it matters for the head's short onset window (§4.12).
2. **§2 step 1, speed of sound:** the spec never says to pass the config's speed of sound to pyroomacoustics. `pra.constants` (default 343) and `inverse_sabine(..., c=)` both take it. I set both from `build.speed_of_sound_m_s`. Otherwise a config with c ≠ 343 would build a table inconsistent with its own lag limit.
3. **§1, GCC-PHAT details that change the numbers:**
   - FFT length: I zero-padded to 2N so the correlation does not wrap.
   - PHAT regularization: I divide by max(|X|, 1e-12 · max|X|).
   - Rounding of the lag limit: floor(max_lag × fs × upsample).
   - The parabola is fitted on the upsampled correlation, with its offset clamped to ±0.5.
   - Neighbors of a peak at the edge of the search range are taken from outside the range.

   None of these is stated. Two correct implementations will therefore not be bit-identical, which undercuts the "share the table file" plan.
4. **§2 step 7, "average it":** `measure_rt60()` returns one value per (mic, source), and there is one room per heading. I averaged all 3,200 values. The spec should also say which decay fit is used (I used the default).
5. **AT12 asks for `--jobs 4`.** I ran 3 workers because of the CPU cap. Fine, but the test should say "any N > 1".
6. **AT6, "wrong side of zero":** this is undefined for the 80 cells whose echo-free value is 0 (directly ahead and directly behind). I excluded them. The thresholds are also so loose for point mics (100% pass, largest deviation 3.5 µs against a limit of 20.8 µs) that they would miss a moderate regression. Suggest a tighter point-mic bar, e.g. 99% of cells within 5 µs.
7. **AT11:** it says what a correct function must not return, but not what it should return. I got 170 µs, a plausible-looking wrong value. Acceptable for this test, but the report should not imply the estimator handles inverted channels.
8. **Mic-noise draw order** (step 5.4, when SNR is a number): the spec doesn't say whether the noise is one (2, N) array or left then right. I drew one (2, N) array. This was not exercised, since SNR is "none".

**`environment.md`**

9. **AT17.1, "exactly twice": Wrong.** It does not hold in floating point, because the reading is added before the subtraction (error about 6e-14 µs). The test should use a 1e-9 µs tolerance, or compare `sigma_us · z[t]` directly.
10. **AT15.1 and AT16 need starts "from each of the 1,600 start cells",** but the interface gives no way to choose a start. I searched training episodes for one starting in each cell. Add a test-only hook (e.g. `reset_to(heading_idx, source_idx, draws)`) or say how tests should reach each cell.
11. **The formula front end's mic spacing and speed of sound:** the run config has no b or c, and the formula front end needs them. I used 0.18 m and 343 m/s as constructor arguments. Should they come from the table config of the room being imitated?
12. **`hidden_state()` after the episode ends:** after declaring, or after a turn that hits the step limit, the heading may have changed with no new reading taken, so "the last raw reading r_t" is stale. I return the last reading actually taken. Specify this.
13. **A declaration as the 50th action:** I gave it the declaration reward (declare is checked before the step limit, following the order in §2). §4.6's "50 actions; then the episode ends with no declaration reward" reads consistently with that, but say it explicitly.
14. **Action validation:** `action in (0, 1, 2, 3)` also accepts `True`, `1.0` and numpy integers. State the accepted types.
15. **AT16.4, "none of them reveals the heading":** this can't be tested beyond checking the types of the return values. Reword.

**`interfaces.md` and `grid_and_seeding.md`**

16. **Argument order is inconsistent:**
   - `formula_itd_us(source_idx, heading_idx, …)`, `relative_idx(source, heading)` and `signed_steps(source, heading)` put the source first.
   - The table index `[heading][source]` and `reading_us(heading_idx, source_idx, u)` put the heading first.

   This is an easy source of swapped-argument bugs, and AT4 would not catch a swap. Pick one order, or require keyword arguments.
17. **The location of built tables** (`.cache/tables/`) is fixed, but the `table_id` doesn't encode the build seed or K. Two tables with the same id and different K would overwrite each other. Minor.
18. **The config value types are loose.** `rt60_target_s = 0` (int) vs `0.0`, and `mic_snr_db` / `max_lag_us` may be a string or a number. I accept int or float for numbers and validate the special strings. The schema should say this.
19. **AT8.6 reference values:** recorded here with numpy 2.5.4: `episode_draws(20261116, "test", 0, 50)` gives a = 29, b = 38, u[0] = 0.98271501843…, z[0] = 0.34059909270…. The team could adopt these.

**`spec.md`**

20. **§4.9 baselines are underspecified, and the details matter at high noise.** Unstated:
   - whether the ±40 edge is inclusive;
   - which way to turn when the first reading is centered and the check forbids declaring;
   - whether "k readings" includes the triggering reading;
   - whether gathering happens before the first turn;
   - what to do after a non-centered mean;
   - whether a gather resets after a turn.

   My choices are in the rules table above. They reproduce the homework to within about 1 point at σ ≤ 80, but differ by 8–16 points at σ 160.
21. **§4.6 "Why 1000":** "+9 points at σ 40 and +15 at σ 80" should become "+7 and +14 (room table, 40,000 episodes)".
22. **OQ18 / §4.9 "the check is needed only when the first reading is centered":** this is true at σ ≤ 20 only. From σ 40 the starts next to directly behind matter too, and at σ 80 they carry more of the check's value than directly behind (Q4).
23. **§4.4 / OQ4, "at σ 160 the hand-written policies dithered until the step limit":** this is true only for the listening rules (12–20% timeouts). No memory and check never time out at σ 160.
24. **§4.8 evaluation size:** at 1,000 paired episodes the SE of the check-vs-no-memory gap is about 4.7 points, and of the +7 listening gain at σ 40 about 2 points. That is enough to see either. It is not enough for differences of 1–2 points, such as the "match the check within a margin" bar in OQ17.
25. **§4.2 "Record the measured RT60":** recorded, 0.490 s. The image-source room runs about 23% longer than the Sabine target, consistently with the earlier spike.

## Files

- `RESULTS.md`: this file.
- `soundloc/`: the spike build of the component specs.
- `configs/`: the R0 and echo-free table configs and the example run config.
- `build_table.py`, `run_experiment.py`, `analyze.py`, `rules.py`: the scripts.
- `check.py`: the acceptance checks (plain asserts).
- `results/episodes.npz` (3.4 MB): per-episode actions, listens and error for every cell.
- `results/summary.json`: every metric per cell, including by starting direction.
- `results/tables.md`: all tables.
- `results/checks.json`: acceptance-check numbers, timings and speed.
- `fig_completion_by_direction.png`: completion by starting direction, R0 table.
- `.cache/room_recheck/` (gitignored): the two tables (`r0__white50__points.npz`, sha256 in `checks.json`; `anechoic__white50__points.npz`), build logs and timing files.
