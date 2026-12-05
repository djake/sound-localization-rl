# Spike: simulated head + ILD + several training rooms (draft proposals a–f)

**Date:** 2026-12-04 (runs finished early on 12-05) · **Status:** throwaway pilot, not project code. Inputs for the team's open decisions, not decisions. All code and agents are AI-written; the learning rules in `throwaway_algorithms/` are throwaway (D24).

## So what (plain language)

- **The rooms don't matter, because the early-sound window hides them.** The recommended estimator reads only the first 5 ms after the sound arrives, before most echoes. In all 7 rooms (measured RT60 0.19–0.72 s), every cell's ITD and ILD matches the echo-free head to within 6.5 µs and about 0.05 dB. The rooms really are different: over the full 100 ms the ILD at 90° drops from 11.9 dB (echo-free) to 3.8 dB (most reverberant room). The 5 ms window removes that difference. **So training on 4 rooms adds cost and changes nothing the agent can sense, and the held-out-room test (H4) passes trivially.** Agents lost under 0.2 points of return in held-out rooms. If the team wants rooms to matter, it has to use a longer window, a nearer wall, or a different sound.
- **Pass/fail check (b): it passes at the base noise and fails without noise.** A nearest-mean classifier given one continuous ITD + ILD reading tells front from back 81.5% of the time at σ = 20 µs (with the proposed σ_ILD = 0.8 dB). The figure is the same within a room and across rooms. With no added noise it gets 95%. What a tabular agent actually sees, the binned values, is only 54% (50% is chance). **The front–back question survives**: one reading cannot settle a source that starts dead ahead or dead behind.
- **ILD is a clean, reliable cue.** Its sign is correct in 100% of cells in every room, and only 1 reading in 300,000 is on the wrong side. Its curve is bumpy, dipping near 90°, so it says left or right, not how far. Each reading carries about 0.87 dB of built-in burst-to-burst scatter even with no added noise.
- **Recommended:** ILD centre-bin edges **±2.0 dB** (half the 3.55 dB that one turn from centre gives, matching how ±40 µs halves ITD's 86 µs). Noise dial **σ_ILD = 0.04 dB per µs of σ_ITD**, i.e. 0.8 dB at the base 20 µs, which is close to the draft's 1 dB. The ITD bin edges (±40, ±260 µs) still work with the head.
- **Adding ILD helps a little, in a specific way.** A rule that declares only when *both* cues read centred beats the ITD-only check rule by about 5 points at σ = 40 and 80 µs. It does so by double-checking before declaring, not by turning better. It falls apart at σ = 160 µs (21% timeouts). Using ILD only as a tie-breaker is slightly *worse* than check.
- **Learning agents with ILD in their state (B + ILD) clearly beat plain B at σ = 80 µs: 969–970 against 960 (median of 16 seeds).** That is also about 9–10 points above the best hand-written rule. At σ = 20 µs everything ties at about 988. Both state designs still turn before declaring when the first reading is centred (H2, 99–100%), and both listen about 6–8 times more at σ = 80 than at σ = 20 (H3).
- **The ×10 reward is still needed.** Under reward 100, extra listening lowers return at every noise level. Under 1000, one extra reading gains +6.3 points at σ = 40 and +13.7 at σ = 80.
- **Cost on this laptop:** about 17 core-minutes per room table (24 for the smaller room), and all 8 tables took 28 minutes on 5 workers. One 400,000-episode learning run takes 23–30 s. Compute is not a constraint.

**Measured vs inferred.** Every number in the tables below was measured. Text marked *inference* is my interpretation.

## The question

Before the team freezes the new design (a head in every experiment, ITD + ILD readings, several training rooms), test drafts (a)–(f): is one broadband early-window ILD a reliable cue across rooms? Does one ITD + ILD reading leave front/back unresolved, so that turning still matters? What ILD bins and noise scale should be used? Do the hand-written rules and simple learners change? Does the ×10 reward still make listening pay?

**Terms.** *ITD*: arrival-time difference between the ears, t_right − t_left, in µs, positive when the source is on the left. *ILD*: level difference, 10·log10(E_left/E_right) in dB, positive when the left ear is louder. *RT60*: time for sound in the room to fade by 60 dB, a standard measure of how echoey a room is. *Cell*: one (head heading, source direction) pair; a table has 40 × 40 cells × K = 200 readings. *σ*: added "internal" noise. *Return*: an episode's total reward (oracle 989, declaring at once 499). *Completion*: declaring within 9° of the source. *SE*: standard error. *Seed*: one independent training run.

## Setup

### Rooms

The R0 geometry (6 × 5 × 3 m, head at (2.6, 2.2, 1.2) m, source 1.75 m away) is kept for the 4 training rooms and for held-out rooms H1 and H2. H3 also changes the size and the head position. RT60 was measured with `rooms_rt60.py`: an omni mic at the head position, 8 source directions, image-source order 60, T30 per octave band. The summary value is the **mean of the 500 Hz–4 kHz octaves**, where a white-noise burst carries its energy.

| Room | Floor | Ceiling | West/East walls (x) | South / North walls (y) | RT60 0.5–4 kHz | RT60 by octave 125 / 250 / 500 / 1k / 2k / 4k / 8k Hz |
|---|---|---|---|---|---|---|
| T1 | perforated_veneered_chipboard | mineral_wool_50mm_40kgm3 | curtains_cotton_0.5 | chairs_upholstered_leather / carpet_hairy | **0.19 s** | 0.57 / 0.37 / 0.20 / 0.16 / 0.16 / 0.22 / 0.21 |
| T2 | carpet_6mm_closed_cell_foam | acoustical_plaster_25mm | facing_brick | curtains_velvet | **0.41 s** | 2.04 / 1.55 / 0.67 / 0.34 / 0.32 / 0.29 / 0.30 |
| T3 | carpet_6mm_closed_cell_foam | cocos_fibre_roll_29mm | carpet_hairy | smooth_brickwork_10mm_pointing | **0.60 s** | 1.57 / 1.29 / 0.88 / 0.54 / 0.54 / 0.43 / 0.51 |
| T4 | carpet_thin | felt_5mm | smooth_brickwork_10mm_pointing | chairs_unoccupied_plastic / smooth_brickwork_10mm_pointing | **0.72 s** | 1.61 / 1.23 / 0.98 / 0.81 / 0.60 / 0.48 / 0.54 |
| H1 | audience_1_m2 | hanging_absorber_panels_2 | curtains_fabric | curtains_densely_woven | **0.22 s** | 1.65 / 1.47 / 0.47 / 0.15 / 0.15 / 0.13 / 0.10 |
| H2 | carpet_rubber_5mm | curtains_cotton_0.33 | blinds_open | blinds_open | **0.55 s** | 1.80 / 1.75 / 1.11 / 0.59 / 0.29 / 0.23 / 0.20 |
| H3: 5.2 × 4.4 × 2.7 m, head (2.4, 2.1, 1.3) m | audience_floor | curtains_glass_mat | blinds_half_open | curtains_cotton_0.33 | **0.41 s** | 1.71 / 1.28 / 0.77 / 0.42 / 0.22 / 0.21 / 0.19 |

No held-out room uses any material from a training room. In H3 a source comes within 0.35 m of the south wall, so its echoes arrive earlier.

**How the materials were chosen (and a warning).** My first hand-picked sets missed badly. A "dead" set with Sabine RT60 0.20 s measured 1.1–1.3 s. The image-source shoebox is not a diffuse room: when one pair of parallel surfaces is much harder than the rest (two plasterboard walls, say), sound bounces between them and decays slowly ("flutter"). Sets with similar absorption on every surface behave. `room_search.py` (160 random balanced sets) and `room_hand.py` (28 hand-made sets) measured the candidates; the table above is the selection. Also, broadband RT60 is dominated by 125–250 Hz, where most of these materials barely absorb, so broadband values run to 1–2.6 s (`results/rooms.json`). Many materials end up in odd places (a carpet on a wall). Only the numbers matter to the simulator.

### Head, tables, estimator

- MIT KEMAR, normal pinna, `interp_order=None`. The SOFA file was copied from `.cache/kemar_followup/sofa`, and nothing was downloaded.
- **100 ms shortcut** (image sources arriving after 100 ms are switched off; reflection order 30). I re-verified it for frequency-dependent materials (`verify_shortcut.py`): the largest difference from the full computation was 5–7 × 10⁻⁵ against a peak of 0.26–0.33, on 8 cells in 2 rooms. Memory peaked at 1.3 GB per worker.
- **Estimator, one window for both cues:** onset where the combined level of both ears reaches 10% of its maximum, minus 0.5 ms; a 5 ms Hann window. ITD: GCC-PHAT zeroed outside 200 Hz–8 kHz, 16× upsampling, lag ±1 ms, largest positive peak. **ILD (draft a): energy of the same Hann-windowed 5 ms, all frequencies.** A 200 Hz–8 kHz variant (`ild_band_db`) is stored too; it runs about 10–15% smaller near the side.
- Tables: `.cache/head_ild_pilot/table_<room>.npz` with `itd_us`, `ild_db`, `ild_band_db` (float32, 40 × 40 × 200, `[heading][source][k]`), the early responses, and metadata. Each cell has its own generator (seed 138, spawn key (table, heading, source)). Reading k of ITD and of ILD come from the **same burst**.

### Environment and seeding extension

`scaffold/env.py` follows `environment.md`, except that a reading is a pair `(itd_us, ild_db)`.

- **Seeding (extension of `grid_and_seeding.md` §2).** The generator is built exactly as in the spec, and `a, b, u, z` are drawn first, so they are bit-identical to the spec recipe (checked in `check.py`, including the learning pilot's AT8.6 values). Two draws are appended: `z_ild = rng.standard_normal(step_limit + 1)` and then `room = rng.integers(0, n_rooms)`. Drawing `z_ild` before `room` keeps it independent of the number of rooms.
- **Training:** room = `rooms[draws.room]`, uniform per episode.
- **Validation/test:** room = `rooms[(episode_idx // 40) % n_rooms]`. Each block of 40 episodes, one per starting direction, sits in one room, so starting directions stay balanced within every room.
- **Readings:** o_ITD = ITD[k] + σ_ITD·z[t], and o_ILD = ILD[k] + σ_ILD·z_ild[t], with k = floor(u[t]·K) shared by both. The two noises are independent (measured correlation +0.002).
- Reward 1000·(1 − error/π), −1 per action, 50-action limit. Reward 100 is recomputed from each episode's (error, actions).

### Reproduce (from the repo root; about 45 minutes in total on 5 workers)

```
.venv/bin/python spikes/head_ild_pilot/check.py                 # scaffolding checks, ~20 s
.venv/bin/python spikes/head_ild_pilot/room_search.py 0 160     # optional: material search, ~3 min
.venv/bin/python spikes/head_ild_pilot/room_hand.py             # optional: hand-made candidates, ~2 min
.venv/bin/python spikes/head_ild_pilot/rooms_rt60.py 60         # RT60 of the chosen rooms -> results/rooms.json
.venv/bin/python spikes/head_ild_pilot/verify_shortcut.py       # 100 ms shortcut with octave-band materials, ~2 min
.venv/bin/python spikes/head_ild_pilot/build_tables.py --workers 5   # 8 tables, ~28 min
.venv/bin/python spikes/head_ild_pilot/analyze_tables.py        # parts 1-4 -> tables_summary.json, fig_ild_vs_direction.png
.venv/bin/python spikes/head_ild_pilot/control_full_window.py   # full-window control
.venv/bin/python spikes/head_ild_pilot/run_rules.py             # part 5, ~1 min -> rules_summary.json
.venv/bin/python spikes/head_ild_pilot/analyze_rules.py         # rules_tables.md, fig_completion_by_direction.png
.venv/bin/python spikes/head_ild_pilot/run_learning.py --seeds 16                          # part 6, ~6 min
.venv/bin/python spikes/head_ild_pilot/run_learning.py --episodes 1000000 --only BI        # levelling-off check, ~6 min
.venv/bin/python spikes/head_ild_pilot/analyze_learning.py      # (and: analyze_learning.py 1000000)
```

**Versions and machine:** Python 3.12.11, numpy 2.5.4, scipy 1.18.1, pyroomacoustics 0.10.1, matplotlib 3.11.2; nothing was installed. Apple M3 Pro (11 cores, 18 GB), macOS 27.2. Other agents' jobs kept the load average at about 15 throughout, so all timings are upper bounds.

## Findings

### 1. Tables and acceptance checks (`results/tables_summary.json`)

| Check | Result |
|---|---|
| **AT4** (echo-free cells with the same relative direction agree), spec wording on cell **means** | **Fails as worded: 12.2 µs** (limit 2 µs). Cause: each cell has its own 200 random bursts, and 0.08% of readings are outliers above 100 µs, so a mean also picks up sampling noise. On medians it is **3.3 µs**; on means after dropping outliers, **2.8 µs**. ILD: 0.56 dB on means, 0.65 dB on medians. The rotation itself is right (see AT5 and the curve). |
| **AT5** (echo-free table against raw KEMAR responses, same estimator, 40 bursts) | ITD largest difference **1.3 µs** (limit 20.8 µs). ILD largest **0.38 dB** (median 0.08 dB). |
| **AT6-style ITD** (cells whose median is within 1 sample of echo-free; cells on the wrong side) | **100% of cells, 0 wrong side, in all 7 rooms.** Largest cell deviation 2.6–4.6 µs (training and H1/H2) and 6.5 µs (H3). Readings off by more than 100 µs: 0.08–0.09%. |
| **AT6-style ILD**, my threshold **1 dB** | **100% of cells within 1 dB** (and within 2 dB), 0 wrong side, every room. Median absolute cell deviation 0.04–0.05 dB. Single readings are off by more than 1 dB 22% of the time and by more than 3 dB 0.7–0.8%; that is burst scatter, which is the same in the echo-free table. |

**Build time** (`results/build_timing.json`; measured; 5 workers on a busy machine):

| Table | Core-minutes (impulse responses + readings) | Wall-clock in the shared pool |
|---|---|---|
| Echo-free | 2.7 (0.4 + 2.3) | 0.6 min |
| T1–T4, H1, H2 (6 × 5 × 3 m) | 16.6–18.1 (12.7–13.7 + about 4) | 3.7–4.2 min each |
| H3 (smaller room, more echoes within 100 ms) | 24.5 (19.6 + 4.9) | 5.5 min |
| **All 8 tables** | **about 128 core-minutes** | **27.8 min** |

The impulse-response step is about 4× slower than in the follow-up spike (about 20 s per heading here against 4.7 s there). *Inference:* the cause is the frequency-dependent materials, which make pyroomacoustics simulate each octave band. Readings with both cues cost about 0.6 ms each.

### 2. What ILD looks like

![ILD and ITD vs direction](fig_ild_vs_direction.png)

*All 8 curves lie on top of one another; that is the finding.*

| Direction (left side; the right is the mirror image) | 0° | 9° | 18° | 45° | 72° | 90° | 108° | 135° | 162° | 171° | 180° |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ILD, early window (dB, every room) | 0.0 | 3.6 | 6.5 | 11.1 | 17.0 | 12.4 | 18.1 | 10.3 | 3.5 | 1.5 | 0.0 |
| ITD, early window (µs) | 0 | 86 | 172 | 388 | 583 | 736 | 771 | 401 | 174 | 87 | 0 |
| ILD, full 100 ms, echo-free → T1 → T4 (dB, at 90°) | | | | | | 11.9 → 7.6 → 3.8 | | | | | |

- **Reverb shrinks early-window ILD by 0%.** The room-to-echo-free ratio is 1.000 in every room (median over directions with |ILD| > 1 dB). The full-window control (`control_full_window.py`) shows how much it would shrink without the early window: ILD at 90° falls to 7.6, 5.4, 4.2 and 3.8 dB in T1–T4. The early window throws away exactly the part that differs between rooms. *Inference:* a 5 ms Hann window is dominated by the direct sound. The first echo arrives 2.6–3.6 ms after it, where the taper has already faded.
- **Burst-to-burst scatter: 0.87 dB SD** (median over cells; 90th percentile 1.37 dB). It is identical with and without echoes, because a 5 ms snippet of random noise has a random spectrum. ITD scatter is 1.6 µs. So σ = 0 is not noise-free for ILD: the floor is roughly what draft (e) proposed adding at σ_ITD = 20 µs.
- **Consistent sign:** in every room, 100% of off-axis cells have the correct ILD sign, and only about 1 reading out of 304,000 in some rooms are wrong (all at 171°/189°, next to directly behind, where ILD is 1.5 dB). Dead ahead and dead behind read 0, as they should.
- **Front/back asymmetry:** one turn from dead ahead gives 3.55 dB, but one turn from dead behind gives only 1.45 dB. ITD is the same in both cases (86 against 87 µs). This is the only front/back information a 3-bin ILD carries (section 4).
- **Not monotonic:** ILD dips to 12.4 dB at 90° between peaks of 17.0 dB (72°) and 18.1 dB (108°), and ITD also peaks at 108°. Both cues give a reliable side but a poor distance from the nose beyond about 45°.

### 3. Pass/fail check (b): one-reading front/back accuracy

Classifier: nearest mean per mirror pair (φ against 180° − φ), as `fb_accuracy` in `spikes/kemar_head/spike_kemar.py`. Each feature is scaled by its within-class SD (needed to combine µs with dB). Readings are pooled over all 40 headings, because an agent doesn't know its heading. Train on half the bursts, test on the other half. The mean is over all 19 pairs, including 0°/180°, which is always about 50%. Base noise = σ_ITD 20 µs with σ_ILD 0.8 dB, the proposed scale.

| Room | ITD only, σ 0 | ILD only, σ 0 | ITD + ILD, σ 0 | ITD only, base | ILD only, base | **ITD + ILD, base** | ITD + ILD, base with draft 1 dB | ITD + ILD, σ 80 | **Binned (5 ITD × 3 ILD bins), base** |
|---|---|---|---|---|---|---|---|---|---|
| Echo-free | 92.2% | 76.1% | 94.9% | 65.5% | 71.6% | **81.6%** | 79.8% | 64.3% | 54.3% |
| T1 / T2 / T3 / T4 | 89.5–89.8% | 76.0–76.3% | 94.3–94.7% | 65.2–65.5% | 71.4–71.6% | **81.5–81.6%** | 79.6–80.0% | 63.9–64.5% | 54.2–54.3% |
| H1 / H2 / H3 | 89.6–91.4% | 76.1–76.2% | 93.4–94.8% | 65.4–65.7% | 71.5–71.6% | **81.3–81.5%** | 79.5–79.8% | 64.1–64.4% | 54.2–54.3% |
| **Across rooms** (means from the 4 training rooms, tested on H1 / H2 / H3) | 89.5–90.9% | 76.1–76.2% | 94.1–94.5% | 65.4–65.6% | 71.5–71.6% | **81.5%** | 79.7–79.8% | 64.1–64.4% | — |

- **(b) passes at the base noise and above, within and across rooms: 81.5% < 90%.** Across rooms the figure is the same as within a room, because the rooms are acoustically identical in the early window.
- **(b) fails with no added noise: 94–95%.** ITD alone already reaches 90%, ILD alone 76%.
- **Accuracy is very uneven by direction** (T1, ITD + ILD, base): 50% at 0°/180°, 85–95% at 9°–36° from the axis, 57–67% at 45°–63°, and **99–100% at 72°/108° and 81°/99°**. Near the side, one reading settles front/back (ITD 583 against 771 µs at 72°/108°). Turning toward the sound resolves those starts anyway, so *inference*: it does not threaten H2.
- **What a tabular agent can use is far less: 54%** with 5 ITD bins × 3 ILD bins at base (55% at σ 0; 50% with ITD bins alone). Nearly all of that comes from the 9°/171° pair, through the ILD asymmetry in section 2.
- **What would make (b) pass at σ = 0:** nothing needs to change if σ = 0 stays out of the experiments (the sweep starts at 10, which this spike did not test for (b)), or if (b) is judged on what the agent observes (binned: 55%). Raising the ILD noise alone would not do it: ITD alone gives 90% at σ = 0. *Recommendation:* reword (b) as "on the agent's observation, at every σ in the sweep". That costs nothing.

### 4. Bins and noise scale

**ILD centre edge ±2.0 dB.** One turn from centre gives 3.55 dB in every room; half of that is 1.78, rounded to 2.0. A centred source then reads "centre" 100% of the time at σ 0 and 98.6% at base. One turn off reads "left/right" 100% at σ 0 and 96.6% at base. At 18°–162° the correct side bin shows up 99.7% of the time at base. One turn from **behind** reads "centre" 98% of the time at σ 0 and 74% at base. That is the front/back hint the BI state can use. The alternative edge, the full 3.55 dB, would put one turn from centre on the bin edge (about 50/50), so I don't recommend it.

**Noise scale σ_ILD = 0.04 dB/µs × σ_ITD**, giving 0.4, 0.8, 1.6, 3.2 and 6.4 dB for σ_ITD = 10–160 µs. Reasoning: make the signal change per turn near centre equal to the same multiple of the noise for both cues, 3.55 dB / 85.9 µs = 0.0413 dB/µs. The draft's 1 dB at 20 µs (0.05) is close. With it, ITD + ILD front/back accuracy at base is 79.8% instead of 81.6%. Note that ILD carries a fixed extra 0.87 dB of scatter on top. At σ_ITD = 20 the total ILD SD is about 1.2 dB, so ILD is somewhat noisier than ITD per turn at low σ.

**ITD bins (±40, ±260 µs) still work.** At σ 0 every relative direction falls 100% into one bin. The nearest grid values to the edges are 86 µs (46 µs from ±40), and 214 µs at 27° and 294 µs at 36° (34 µs from ±260). Behind: 220 µs at 153° and 312 µs at 144°. The far bins cover 36°–144°; the head's larger and bumpier curve stays inside them (all values above 260 µs, peak 771 µs). At base, a centred source reads "centre" 95.6% of the time and one turn off reads "left" 99.0%.

### 5. Hand-written rules (`results/rules_tables.md` has every table; 40,000 balanced episodes per cell)

Rules: random, declare at once, oracle; no memory, check, check + k (k = 2, 4), defined exactly as in `spikes/room_recheck/rules.py` (ITD only).

- **Both-cues** (the new rule, `scaffold/baselines.py`). side_ITD is ±1 when |ITD| > 40 µs, else 0. side_ILD is ±1 when |ILD| > 2 dB, else 0. side = side_ILD if it is nonzero, else side_ITD. So when the cues agree it goes that way; when ITD is centred but ILD is not, ILD breaks the tie; when they point opposite ways, ILD wins; when ILD is centred, ITD decides. If side ≠ 0, turn that way. If side = 0, declare if it has already turned; otherwise turn toward the sign of ILD (of ITD if ILD is exactly 0; left if both are 0). Both-cues + k gathers k readings when a reading has side = 0 and decides on the means, exactly like check + k.
- **Both-cues tie-break** (a variant added after the first run). ILD matters only when the two cues point opposite ways; ITD alone decides "centred", and so when to declare.

**Training rooms, return (reward 1000) ± SE:**

| Rule | σ 0 | σ 10 | σ 20 | σ 40 | σ 80 | σ 160 |
|---|---|---|---|---|---|---|
| No memory | 964.5 | 964.5 | 964.5 | 956.1 | 930.2 | 877.6 |
| Check | 988.9 | 988.9 | 988.0 ± 0.1 | 976.8 ± 0.3 | 946.6 ± 0.6 | **892.6 ± 0.9** |
| Check + 2 | 987.9 | 987.9 | 987.8 | 983.1 ± 0.2 | **960.3 ± 0.4** | 812.6 ± 1.7 |
| Check + 4 | 985.8 | 985.8 | 985.7 | **983.5 ± 0.1** | 953.9 ± 0.7 | 732.2 ± 2.1 |
| **Both-cues** | **989.0** | 988.9 | **988.5 ± 0.1** | 982.2 ± 0.3 | 951.4 ± 0.6 | 718.7 ± 2.1 |
| Both-cues + 2 | 987.9 | 987.9 | 987.7 | **983.9 ± 0.2** | 804.0 ± 1.9 | 139.4 ± 2.0 |
| Both-cues tie-break | 988.9 | 988.9 | 987.9 | 975.5 | 942.2 | 880.8 |
| Oracle / declare at once / random | 989.0 / 499.0 / 496.2 | | | | | |

Completion, actions, listens and timeouts (training rooms, σ 40 / 80 / 160):

| Rule | Completion | Mean actions | Mean listens | Timeouts |
|---|---|---|---|---|
| Check | 99.6 / 92.8 / 68.4% | 11.6 / 12.2 / 13.1 | 0 | 0 / 0 / 0.1% |
| Check + 2 | 99.9 / 98.8 / 77.7% | 13.4 / 17.0 / 26.4 | 1.27 / 1.88 / 2.78 | 0 / 0.3 / 12.1% |
| Both-cues | 99.7 / 97.8 / 70.0% | 12.6 / 17.6 / 29.4 | 0 | 0 / 0.8 / **21.1%** |
| Both-cues + 2 | 99.9 / 83.8 / 18.4% | 14.4 / 28.5 / 46.1 | 1.20 / 2.03 / 1.37 | 0 / **15.9 / 80.8%** |

Paired differences, return at reward 1000 / reward 100 (± SE):

| | σ 20 | σ 40 | σ 80 | σ 160 |
|---|---|---|---|---|
| Both-cues − check | +0.5 ± 0.1 / +0.02 | **+5.3 ± 0.3** / −0.37 | **+4.8 ± 0.8** / −4.46 | −173.9 / −32.1 |
| Both-cues tie-break − check | −0.1 / −0.01 | −1.3 ± 0.3 / −0.11 | −4.4 ± 0.6 / −0.36 | −11.8 / −1.14 |
| Check + 2 − check (does one more reading pay?) | −0.3 ± 0.1 / −1.00 | **+6.3 ± 0.3** / −0.96 | **+13.7 ± 0.6** / −3.00 | −80.0 / −20.0 |
| Check − no memory (value of the front/back check) | +23.5 / +1.87 | +20.7 / +1.63 | +16.4 / +1.22 | +15.0 / +1.01 |

![Completion by starting direction](fig_completion_by_direction.png)

- **Where both-cues helps.** At σ 40 its +5.3 points come mostly (4.3 points) from the 30 starts away from ahead and behind: it declares one step off less often, because it needs ILD to read centred as well. At σ 80, 4.1 of its 4.8 points come from the 5 starts within 18° of directly behind (completion there 90% against 81% for check; directly behind 82% against 66%). It pays for this with more actions (17.6 against 12.2 at σ 80). Under reward 100 that extra caution loses (−4.5).
- **Why it collapses.** It declares only when *both* noisy tests read centred. At σ 80 each passes only about 40–50% of the time even when facing the source, so the rule oscillates around it. *Inference:* using ILD as a stricter check on declaring is what helps; using it to choose the turn direction does not (the tie-break variant is worse). Turning toward ITD's sign is already almost always right.
- **Held-out rooms:** every rule's return in H1, H2 and H3 is within 0.4 points of the training rooms at every σ (check at σ 80: 946.6 / 946.8 / 946.6 / 946.8). Per training room the spread is 945.7–947.6.
- **Reward ×10 (question 5).** Under 1000, one extra reading pays at σ 40 (+6.3) and σ 80 (+13.7). These numbers match the point-mic room recheck (+7.1 / +14.0). Under 100 it never pays (−0.96 to −20). Nothing in the new setup argues against ×10.
- The front/back check is worth 23.5 points at σ 20, as with point mics (23.6). Its value still sits mostly on the directly-behind start.

### 6. Throwaway learning agents (`results/learning_summary.json`)

Tabular Q-learning and SARSA, ε-greedy, γ = 1. Initial Q = 1000; α from 0.01 down to 0.001 and ε from 0.1 down to 0.01, linearly over the first 200,000 episodes (the learning-pilot settings, not retuned). States: **B** (§4.7 Option B on ITD, 360 states) and **BI** = B × the ILD bin of the mean ILD at the current heading (1,080 states, 660 reachable). Trained on the 4 training rooms. Greedy validation: 1,000 episodes every 5,000. Final numbers: 40,000 balanced test episodes per room set. **16 seeds** per cell (doubled from 8, since runs were fast), 400,000 episodes, plus 8 BI seeds at 1,000,000 episodes as a check.

| σ_ITD | State | Algorithm | Final return, median [min–max] | Best rule (test) | Median − best rule | Episodes to reach best rule within 2 points (median) | Listens per episode | Completion | Within 18° ahead / behind | Turns before declaring when first reading is centred | Held-out drop, H1/H2/H3 (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | B | Q | 987.5 [986.4–988.1] | both-cues 988.5 | −1.0 | 70k | 0.85 | 100% | 100 / 100% | 100% | ≤ 0.02 |
| 20 | B | SARSA | 987.9 [987.5–988.3] | 988.5 | −0.6 | 45k | 0.63 | 100% | 100 / 100% | 100% | ≤ 0.01 |
| 20 | BI | Q | 988.0 [979.4–988.5] | 988.5 | −0.5 | 75k | 0.62 | 100% | 99.9 / 100% | 99.9% | ≤ 0.03 |
| 20 | BI | SARSA | 988.1 [986.3–988.7] | 988.5 | −0.4 | 47.5k | 0.59 | 100% | 100 / 100% | 100% | ≤ 0.02 |
| 80 | B | Q | 959.7 [956.6–962.5] | check + 2: 960.3 | −0.6 | 65k (15/16 seeds) | 5.12 | 98.6% | 98.3 / 95.2% | 99.5% | ≤ 0.03 |
| 80 | B | SARSA | 960.6 [949.6–962.8] | 960.3 | +0.3 | 72.5k | 4.60 | 97.8% | 97.3 / 95.4% | 99.9% | ≤ 0.01 |
| 80 | **BI** | Q | **969.1** [831.9–971.2] | 960.3 | **+8.8** | 60k (15/16) | 5.41 | 99.3% | 99.9 / 96.2% | 99.2% | ≤ 0.18 |
| 80 | **BI** | SARSA | **970.0** [960.8–972.0] | 960.3 | **+9.8** | 57.5k | 4.94 | 99.4% | 99.8 / 96.5% | 99.6% | ≤ 0.07 |

![Learning curves](fig_learning_curves.png)

- **B + ILD beats B at σ 80 by about 9.5 points** (medians 969.1 against 959.7 for Q, 970.0 against 960.6 for SARSA; seed SDs about 2–3, apart from one collapsed BI-Q seed at 832). It also beats every hand-written rule (best: check + 2 at 960.3; both-cues 951.4). At σ 20 everything ties within about 1 point of the best rule.
- **Where BI's gain comes from:** completion improves by 1–2 points at *every* starting direction (BI 99–100% everywhere except 92–96% within 9° of behind), not specifically near behind. *Inference:* like the both-cues rule, the agent uses the ILD bin as a second "am I facing it?" test before declaring. Unlike that rule, it learned to listen instead of oscillating. At σ 80 its greedy first action on a centred first reading is "listen" in 15/16 (Q) and 8/16 (SARSA) seeds.
- **H2 (turn before declaring when the first reading is centred): yes**, 99–100% median in every cell (minimum over seeds 92.5%). No seed's greedy policy declares straight away on a centred first reading (`first_centered_greedy_actions`). The ILD bin did not remove the need to check, because dead ahead and dead behind both read ILD ≈ 0.
- **H3 (listen more at higher noise): yes.** Listens go from 0.6–0.85 per episode at σ 20 to 4.6–5.4 at σ 80, and are highest on starts near behind (BI-SARSA σ 80: 7.9 directly behind against about 4.5 elsewhere).
- **H4 (held-out rooms): holds, but trivially.** Every cell's median drop is at most 0.18 points, because the rooms are identical in the early window (section 2). This is not evidence of robust learning.
- **Levelling off:** median change over the last 200k episodes is within ±1 point (BI-Q σ 80: +0.4). At 1,000,000 episodes BI ends at 988.2 / 988.4 (σ 20) and 969.2 / 970.6 (σ 80), within 1 point of the 400k values. Part of the flatness is the decay schedule, which stops learning at 200k.
- **Speed:** a 400k run with 81 validation passes and 160,000 final test episodes takes **23–30 s** (training alone 15–20 s); a 1M run takes 50–67 s. The 128-run grid took **5.6 min** on 5 workers.
- **Stability:** one BI-Q seed at σ 80 collapsed (832, mostly timeouts). This is the learning pilot's "greedy loop" failure, and it is more likely with the larger BI table.

## Answers to the eight questions

1. **(b) passes at base noise, both within a room and across rooms**: 81.5% for one continuous ITD + ILD reading (ITD alone 65%, ILD alone 72%), and 54% on the binned values a tabular agent sees. **It fails at σ = 0** (94–95%). The 72°/108° and 81°/99° pairs reach 99–100% at any σ.
2. **Yes, one broadband early-window ILD is reliable**: correct sign in 100% of cells in all 7 rooms, identical across rooms (median cell deviation 0.04 dB), 0.87 dB built-in scatter. **Edges ±2.0 dB; σ_ILD = 0.04 dB/µs × σ_ITD (0.8 dB at base).**
3. **Yes, the ITD edges still work**: every direction lands in one bin at σ 0, at least 34 µs from an edge. The far bins cover 36°–144°.
4. **ILD changes the rules a little.** Both-cues beats check by +5.3 (σ 40) and +4.8 (σ 80) points. At σ 40 the gain comes from fewer one-step-off declarations; at σ 80, 86% of it comes from the starts within 18° of directly behind. It ties at σ ≤ 20 and loses badly at σ 160 (timeouts). It does not beat check + 2 at σ 80 (951.4 against 960.3).
5. **Yes**: +6.3 (σ 40) and +13.7 (σ 80) points for one extra reading at reward 1000; negative at every σ under reward 100.
6. **Yes, B + ILD beats B by about 9.5 points at σ 80** (ties at σ 20). H2 holds (99–100%), H3 holds (listens ×6–8 from σ 20 to 80), H4 holds trivially (drops ≤ 0.18 points).
7. **Tables:** about 17 core-minutes per 6 × 5 × 3 m room (24.5 for H3; 2.7 echo-free); all 8 in 28 min wall on 5 workers. **Training:** 23–30 s per 400k-episode run including evaluation; the 128-run grid took 5.6 min.
8. **Contradictions** with the drafts and the spec are listed below.

### Where this contradicts the drafts or the spec

| Where | What it says | What this spike found |
|---|---|---|
| Draft (d), multi-room training; spec H4 and E3 | Several rooms make training and transfer meaningful | **With the 5 ms early window, all rooms (RT60 0.19–0.72 s, including a smaller room with a nearer wall) look identical to echo-free** (ILD 0.04 dB, ITD ≤ 6.5 µs). Multi-room training and E3 test nothing. Making rooms matter needs a longer analysis window, closer walls or sources, a farther source, or another sound (OQ6, OQ14). |
| Draft (d), "materials chosen so RT60 spans 0.2–0.7 s" | — | Possible, but only with balanced absorption on every surface (unbalanced sets measured 4–6× the Sabine value), and only if "RT60" means the mid/high octaves. Broadband RT60 is 0.26–2.6 s for the same rooms. |
| Draft (b) | One reading should be below 90% | True at base σ and above (81.5%), false at σ 0 (95%). The answer depends heavily on the classifier: continuous 81.5% against binned 54%. |
| Draft (e), σ_ILD proportional, "σ = 0" | — | ILD already has 0.87 dB of scatter at σ = 0, so σ = 0 is not noise-free for ILD. The proportional constant 0.04 dB/µs (draft 0.05) is fine. |
| New both-cues rule (as briefed: "when they disagree, use ILD") | — | Letting ILD choose the turn direction does not help (tie-break variant −1 to −12 points). What helps is requiring ILD to read centred before declaring, and that breaks down at σ 160. |
| Spec §4.12 and the follow-up spike, table build time | About 5 core-minutes per head table | **About 17 core-minutes** with frequency-dependent materials, because the impulse-response step simulates each octave band (about 4× slower). |
| Spec AT4 | Cell means within 2 µs | Fails with per-cell random bursts (12.2 µs) because of rare estimator outliers. Use medians (3.3 µs) or trimmed means (2.8 µs), and a tolerance of about 5 µs. |
| Spec §3.3, "A new random room every episode: out of scope" | — | Now in scope (one of 4 tables per episode). The cost is the table count, not live simulation. |
| Spec §1 and §4.4, "the agent hears one number"; D5 | — | Now two numbers. The formula front end (OQ20) has no ILD, so tests need a synthetic ILD (as `check.py` does) or a KEMAR table. |

## Spec feedback (ambiguities and things I had to decide)

**Seeding and environment (`grid_and_seeding.md`, `environment.md`)**
1. **How to draw the room** is not specified. I chose to append draws after `z`: `z_ild` (step_limit + 1 standard normals), then `room = integers(0, n_rooms)`. That keeps a, b, u, z bit-identical to the spec recipe and makes `z_ild` independent of the number of rooms. Write the order into the recipe.
2. **The room in validation/test** is not specified. A random room would unbalance starting directions per room. I used `rooms[(episode_idx // 40) % n_rooms]` (one room per block of 40). With 1,000 validation episodes and 4 rooms the blocks split 7/6/6/6. Use a multiple of 160 episodes, or state the imbalance.
3. **ILD noise** needs its own stream (`z_ild`), independent of `z`. Say so, and say that it is scaled by σ_ILD = ratio × σ_ITD, so the same noise pattern is reused across the sweep, as `z` already is.
4. **One k for both cues.** `u[t]` picks the stored reading; ITD and ILD at index k come from the same burst, so they are correlated (that is physical). The spec must say this; drawing them independently would be a different model.
5. **AT17** must cover both channels. "Exactly twice" also needs a floating-point tolerance (already flagged in the room recheck).
6. **`hidden_state()`** should now include the room name, for R4 logs.
7. **The observation type** changes from a float to a pair `(itd_us, ild_db)` in the agent interface, the harness and the state builders. Decide the container (a tuple here) and the field order.

**Table builder and file format (`acoustic_table.md`, `interfaces.md` §3)**
8. **ILD in the file:** I stored `ild_db` (float32, same shape and index as `itd_us`), plus `ild_band_db` as a variant. The metadata needs the ILD definition: window, taper, band, and whether the energy is Hann-weighted (it is here).
9. **"Broadband" in draft (a)** is ambiguous: all frequencies, or the ITD's 200 Hz–8 kHz? The difference is 10–15% near the side; I used all frequencies.
10. **Materials in the config:** `rt60_target_s` + `inverse_sabine` cannot express named frequency-dependent materials. The config needs a `materials` table (six wall names) and an explicit `max_order` for the 100 ms shortcut (30 here, generous).
11. **"Measured RT60"** must name the band (I report the mean of the 500 Hz–4 kHz octave T30s plus every octave) and the decay range (T30). Broadband T30 is dominated by 125 Hz.
12. **The 100 ms shortcut** now runs on octave-band materials; it was re-verified here (5–7e-5 difference). It still relies on the pyroomacoustics internal `room.visibility`, so pin the version.
13. **Geometry constraint:** a held-out room must leave room for a 1.75 m source radius. H3 has a source 0.35 m from a wall. State a minimum clearance.

**Acceptance tests**
14. **AT4 on means fails** with random bursts (12.2 µs). Use medians or trimmed means, and add an ILD tolerance (0.7 dB on medians would pass).
15. **AT6** names "training room R0", which no longer exists as a single room. It should run per training and held-out room, against echo-free with the same estimator. It also needs an ILD version: I used "≥ 95% of cell medians within 1 dB, none on the wrong side by more than 1 dB" (100% pass everywhere). The 1 dB threshold is my choice.
16. **AT5 for ILD:** I compared against raw KEMAR responses with the same estimator (largest 0.38 dB). A tolerance needs choosing; 0.5 dB would pass.

**Draft proposals**
17. **(b)** does not specify the classifier (continuous or binned), the noise level, whether the 0°/180° pair (always 50%) is included, or whether readings are pooled over headings. These choices move the answer from 54% to 95%.
18. **(c)** does not say whether the ILD mean uses the same "since the last turn" window as the ITD mean (I did), or whether a previous-heading ILD bin is included (not included). Size: 1,080 entries, 660 reachable.
19. **(e)** does not say what "σ = 0" means for ILD given the 0.87 dB built-in scatter.
20. **The both-cues rule** as briefed leaves open whether a centred ILD counts as agreement, and whether declaring needs both cues centred. These choices decide whether it beats check or collapses (section 5).
21. **(f)** holds: the ×10 reward is still needed (section 5).

**spec.md**
22. §2's research question ("hears only interaural time differences"), §1, §3.3 (ILD out of scope; "new random room every episode" out of scope), §4.4 ("the agent's only input is ITD"), D5, and §4.8 ("one fixed room R0 for all training") all need updating for the new design.
23. §4.8 evaluation size: with 4 rooms, use 1,000 episodes per starting direction split evenly across rooms (I used 40,000 = 250 per room per direction).

## Limits

- **One sound (white noise), one source distance (1.75 m), one estimator window (5 ms).** "The rooms don't matter" is a result for this window. I did not rerun with longer windows; the full-window control shows the rooms would matter then.
- **The rooms were chosen by RT60 on mid/high frequencies.** Wall placements are acoustically plausible only in the numbers. All 7 rooms are image-source shoeboxes without scattering.
- **(b) used a simple nearest-mean classifier**; a better classifier could do somewhat better. σ = 10 was not run for (b).
- **The learners are throwaway and were not retuned** for the larger BI table. One seed out of 64 BI runs collapsed.
- **Validation (1,000 episodes) chose nothing**; final numbers are from 40,000 test episodes. Agents and rules saw the same test episodes, but agent-versus-rule differences are reported as medians, not paired SEs.
- **Timings come from a machine shared with other jobs** (load average about 15) and are upper bounds.
- **Nothing was cut** from the brief. 16 seeds were run instead of 8, and a 1M-episode check was added.

## Files

| File | What it does |
|---|---|
| `common.py` | Rooms, geometry, KEMAR, the 100 ms shortcut, the ITD + ILD estimator |
| `room_search.py`, `room_hand.py`, `rooms_rt60.py` | Material search and RT60 measurement → `results/room_search.json`, `room_hand.json`, `rooms.json` |
| `verify_shortcut.py` | Shortcut check with octave-band materials → `results/verify_shortcut.json` |
| `build_tables.py` | Head tables → `.cache/head_ild_pilot/table_*.npz`, `results/build_timing.json` |
| `analyze_tables.py` | AT4/AT5/AT6, ILD shape, front/back (b), bins, noise scale → `results/tables_summary.json`, `fig_ild_vs_direction.png` |
| `control_full_window.py` | Full-window ILD per room → `results/control_full_window.json` |
| `scaffold/` | Environment, seeding extension, state builders (B, BI), rules, harness, agent interface. No learning code. |
| `throwaway_algorithms/` | Throwaway Q-learning/SARSA (with a README) |
| `run_rules.py`, `analyze_rules.py` | Part 5 → `results/rules_summary.json`, `results/rules_tables.md`, `fig_completion_by_direction.png` |
| `run_learning.py`, `analyze_learning.py` | Part 6 → `.cache/head_ild_pilot/learn/*.json`, `results/learning_summary.json` (+ `_1000k`), `results/learning_curves.npz`, `fig_learning_curves.png` |
| `check.py` | Plain-assert checks of the scaffolding (all pass) |

Cache (`.cache/head_ild_pilot/`, gitignored, 1.1 GB): the 8 tables with their early responses, per-heading parts, per-run learning JSONs, and logs.
