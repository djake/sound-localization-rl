# Spike: OQ22 (front/back from one reading at 50 ms) and HO4 (an echoey held-out room)

**Date:** 2026-12-05 · **Status:** throwaway follow-up to `spikes/head_ild_pilot/` and `spikes/ild_window/`, not project code. All code is AI-written; the learning rules in `throwaway_algorithms/` are throwaway (D24). Nothing outside `spikes/oq22_ho4/` and `.cache/oq22_ho4/` was written; `spec/` and the earlier spikes' folders and caches were only read.

## So what (plain language)

- **OQ22 passes: one reading still does not settle front versus back with the 50 ms loudness window.** Given one continuous ITD + ILD reading at base noise (σ_ITD 20 µs, σ_ILD 0.5 dB), the pilot's classifier tells front from back **78.0%** of the time on the training-room mix (limit: under 90%). The 5 ms window gave 81.4% on the same data. Every room passes on its own (79.3–86.8%). On the binned values a tabular agent actually sees it is **53.4%** (50% is chance). **Dead ahead against dead behind stays at 50–52%** in every room.
- **What it means for H2:** the reason to turn is intact. On the starts H2 uses (within 18° of ahead and behind), one binned reading is at chance for dead ahead/behind, 74% for ±9° and 55% for ±18°. The level cue's front/back hint is slightly weaker at 50 ms than at 5 ms (74% against 85% on the ±9° pair), so "turns less where the level cue already settles it" has a little less to work with, and how much depends on the room (below).
- **HO4 is built and meets the spec.** Materials no other room uses (floor and ceiling `microperforated_glass_sheets`, west, east and south walls `carpet_soft_10mm`, north wall `ceiling_metal_panel`). Measured RT60 is **0.71 s** (T4: 0.72 s). It passes AT6 (ITD 100% of cells within 1 sample, none on the wrong side; ILD side check 99.74%, failures only one turn from directly behind). At 50 ms it loses slightly **more** loudness difference than T4: 6.5 dB at 90° against 6.9 (echo-free 11.9).
- **HO4 is at least as hard as T4 for the agents, so H4 is no longer tested only on easy rooms.** The ILD window spike's 50 ms agents (trained on T1–T4, not retrained on HO4) score **0.6 points lower in HO4 than in T4 at σ_ITD 80 µs**. The gap is below zero in all 8 seeds for both algorithms (SARSA 966.6 against 967.4; Q 962.7 against 963.4). They lose **about 6 points against echo-free** (SARSA +6.0, all 8 seeds). At σ 20 HO4 and T4 tie, within 0.1 point.
- **Everything reproduces.** The retrained agents match the earlier spike's echo-free and T4 scores exactly (difference 0.0), with identical learning curves. The rules match to 0.0 points. The 5 ms front/back baseline matches the pilot's 81.5% and 54.3%. Q tables are now saved at full precision.
- **Cost: about 40 core-minutes**, half of it the HO4 table.

**Measured against inferred.** Every number was measured. Text marked *inference* is my interpretation.

## Part A: OQ22, front/back from one reading

### Method (fixed in advance, as OQ22 asks)

- **Classifier:** the pilot's `fb_accuracy` (imported unchanged from `spikes/head_ild_pilot/analyze_tables.py`). One mirror pair at a time (φ against 180° − φ), so 19 pairs: 0°/180° plus 9°–81° on each side (90° and 270° are their own mirror image). It assigns a reading to the nearer class mean, with each feature scaled by its within-class SD. Readings are pooled over all 40 headings. It trains on the first 100 bursts of every cell and tests on the other 100.
- **Binned:** the same pairs and split, on (5 ITD bins × 3 ILD bins) of one reading. Each bin code goes to the class with more training readings in it, as the pilot's `fb_binned` does (with nearest-mean on bin codes this is the natural equivalent). ITD edges ±40 and ±260 µs. ILD edge ±1.0 dB at 50 ms and ±2.0 dB for the 5 ms baseline.
- **Noise:** σ_ITD ∈ {0, 20, 40, 80} µs, with σ_ILD = 0.025 dB/µs × σ_ITD at 50 ms and 0.04 at 5 ms, drawn independently for every training and test reading.
- **Data:** ITD from the pilot's stored `itd_us` (5 ms Hann), unchanged. 50 ms ILD from the ILD window spike's `ild_w50` (same bursts as the ITD); 5 ms ILD from the pilot's `ild_db`. Rooms: T1–T4 pooled (the training mix: each direction's readings from the four rooms combined, train and test halves kept apart), each training room, echo-free, and HO4.
- **Pass criterion (pilot):** continuous ITD + ILD at base noise (σ_ITD 20 µs), averaged over all 19 pairs, under 90%.

### Results (`results/oq22_summary.json`, every table in `results/oq22_tables.md`)

**Mean over all 19 pairs / excluding 0°/180°, continuous ITD + ILD:**

| Room | Window | σ 0 | **σ 20 (base)** | σ 40 | σ 80 |
|---|---|---|---|---|---|
| **T1–T4 pooled** | 5 ms | 94.5 / 97.0 | 81.4 / 83.2 | 73.2 / 74.5 | 64.2 / 65.0 |
| **T1–T4 pooled** | **50 ms** | 92.4 / 94.5 | **78.0 / 79.5** | 72.8 / 74.0 | 65.1 / 65.9 |
| echo-free | 50 ms | 96.2 / 98.8 | 86.8 / 88.8 | 78.5 / 80.1 | 67.6 / 68.6 |
| T1 | 50 ms | 94.1 / 96.5 | 84.1 / 85.9 | 76.6 / 78.0 | 66.8 / 67.6 |
| T2 | 50 ms | 93.1 / 95.2 | 81.2 / 82.8 | 74.5 / 75.8 | 65.3 / 66.2 |
| T3 | 50 ms | 92.2 / 94.2 | 79.8 / 81.4 | 73.3 / 74.6 | 64.9 / 65.7 |
| T4 | 50 ms | 92.0 / 94.1 | 79.4 / 81.0 | 73.3 / 74.6 | 64.4 / 65.2 |
| HO4 | 50 ms | 91.8 / 93.9 | 79.3 / 80.9 | 72.9 / 74.2 | 64.3 / 65.0 |

At 5 ms every single room gives 81.4–81.7% at base, as in the pilot.

**Binned (5 ITD × 3 ILD bins), mean over 19 pairs / excluding 0°/180°:**

| Room | Window | σ 0 | **σ 20** | σ 40 | σ 80 |
|---|---|---|---|---|---|
| T1–T4 pooled | 5 ms | 55.1 / 55.4 | 54.2 / 54.5 | 54.3 / 54.5 | 53.9 / 54.1 |
| **T1–T4 pooled** | **50 ms** | 53.2 / 53.3 | **53.4 / 53.5** | 53.8 / 54.0 | 53.7 / 53.8 |
| echo-free / T1 / T2 / T3 / T4 / HO4 | 50 ms | 50.0–53.8 | 51.2 / 53.0 / 53.2 / 53.7 / 53.9 / 53.8 | 52.4–54.1 | 52.9–53.8 |

**Single cues at base, T1–T4 pooled:** ITD alone 65.5% (both windows). ILD alone 71.6% at 5 ms and 66.9% at 50 ms. With bins, ITD alone gives 50.2–50.3%.

**Per pair at base, T1–T4 pooled (left side; the right side matches within 1.5 points), 5 ms → 50 ms:**

| Pair | Continuous ITD + ILD | Binned |
|---|---|---|
| 0°/180° | 50.0 → **51.4** | 50.0 → **51.6** |
| 9°/171° | 89.3 → 79.4 | 85.2 → 74.5 |
| 18°/162° | 95.3 → 84.9 | 52.6 → 54.6 |
| 27°/153° | 94.2 → 83.6 | 50.5 → 51.5 |
| 36°/144° | 85.1 → 80.2 | 51.9 → 51.8 |
| 45°/135° | 67.3 → 70.6 | 50.0 → 50.0 |
| 54°/126° | 57.4 → 63.1 | 50.0 → 50.0 |
| 63°/117° | 61.8 → 55.7 | 50.0 → 50.0 |
| **72°/108° (near side)** | **99.2 → 99.2** | 50.0 → 50.0 |
| **81°/99° (near side)** | **99.6 → 99.6** | 50.0 → 50.0 |

**Dead ahead against dead behind (0°/180°) at base, 50 ms, continuous:** 50.0% echo-free, 51.0–52.2% in the rooms, 51.4% pooled. At σ 0 pooled it reaches 54.4%, because the echoey rooms shift ILD dead ahead differently from dead behind for some headings.

![Front/back accuracy by pair](fig_oq22_by_pair.png)

- **Pass: 78.0% < 90%** on the training mix at base noise, and every room passes alone (highest: echo-free 86.8%). It also passes at every higher noise level. As in the pilot, it fails only at σ = 0 (92.4%), which is not in the sweep.
- **The 50 ms window makes one reading less informative in the rooms and more informative echo-free.** In the rooms, the one-turn ILD near the axis shrinks (T4: 1.79 dB from ahead against 0.84 dB from behind, compared with 3.55 against 1.45 at 5 ms), so the ±9°–36° pairs fall by 5–10 points. Echo-free, the 50 ms ILD is far less scattered (0.18 against 0.87 dB SD) while keeping its 3.5 / 1.5 dB asymmetry, so a continuous reading settles the ±9° and ±18° pairs 98–100% of the time. The rooms order by echoiness (T1 84.1% down to T4/HO4 79.3%).
- **Near the side, one reading settles front/back at any window** (72°/108° and 81°/99°: 99%+), through ITD (583 against 771 µs at 72°/108°). Turning toward the sound resolves those starts anyway (pilot), so *inference*: they do not threaten H2.
- **With bins, the only usable front/back hint is on the ±9° pair** (74.5% pooled at 50 ms). One turn from ahead reads "left" and one turn from behind often reads "centre". That hint depends on the room. In T4 and HO4 one turn from behind gives under 1 dB, inside the ±1 dB centre bin. Echo-free it gives 1.47 dB, outside it, so echo-free the binned ±9° pair falls to 59%.

**What it means for H2** (*inference*): one reading still cannot settle a source that starts dead ahead or dead behind, in any room or with either window, so agents still have a reason to turn. "Turns less where the level cue settles it" now has a smaller and room-dependent target. In the binned state the only such case is the ±9° starts, settled about 72–76% of the time in the echoey rooms and less in echo-free and the quiet rooms. The H2 analysis should be broken down by room, or should treat the ±9° starts as "partly settled" rather than "settled".

## Part B: HO4, the echoey held-out room

### Choosing the materials (`room_search_ho4.py`, `room_hand_ho4.py`, `measure_rt60.py`)

- **Excluded:** the 24 materials used in T1–T4 and HO1–HO3. That leaves only a handful of free materials with mid-band absorption of 0.1–0.35, the range an RT60 near 0.7 s needs: `carpet_soft_10mm`, `wooden_lining`, `chairs_wooden`, `microperforated_glass_sheets`, `double_glazing_inside` and a few harder ones.
- **Random search** (the pilot's balanced-absorption method, 60 candidates; each surface's 500 Hz–4 kHz absorption within ×1.5 of a drawn target): 6 candidates landed in 0.65–0.8 s, all built from `microperforated_glass_sheets` and `carpet_soft_10mm`, one also with `ceiling_metal_panel`. **Hand-made sets** (22, with `wooden_lining`, `chairs_wooden` and `fibre_absorber_2`) jumped from about 0.56–0.60 s to 0.83–1.17 s. Two hard parallel walls flutter, as the pilot warned.
- **Chosen: candidate c43**, the one with three materials:

| Room | Floor | Ceiling | West, east | South | North | RT60 0.5–4 kHz | Octaves 125 / 250 / 500 / 1k / 2k / 4k / 8k Hz | Broadband |
|---|---|---|---|---|---|---|---|---|
| **HO4** | microperforated_glass_sheets | microperforated_glass_sheets | carpet_soft_10mm | carpet_soft_10mm | ceiling_metal_panel | **0.71 s** | 1.99 / 1.98 / 0.81 / 0.48 / 0.68 / 0.87 / 1.25 | 1.21 s |
| T4 (for comparison) | carpet_thin | felt_5mm | smooth_brickwork_10mm_pointing | chairs_unoccupied_plastic | smooth_brickwork_10mm_pointing | 0.72 s | 1.61 / 1.23 / 0.98 / 0.81 / 0.60 / 0.48 / 0.54 | — |

- **HO4's echoes are bright where T4's are dull.** It rings longest at 4 and 8 kHz, while T4 rings longest at 500 Hz–1 kHz. The microperforated glass absorbs well at 500 Hz but hardly at all above 2 kHz. *Inference:* this is why HO4 loses slightly more ILD than T4 at the same RT60, since the head's level difference is mostly a high-frequency effect. It is a real difference in kind, which suits a held-out room. No named-material set was needed as a fallback, so `inverse_sabine` was not used.

### The table (`build_ho4.py`, `results/build_ho4.json`)

- The pilot's pipeline: KEMAR (`interp_order=None`), K = 200 bursts per cell from the pilot's per-cell generator (a fresh table index, 8), the shortcut with max_order 30, the §4.4 onset and the 5 ms ITD estimator (the pilot's `estimate()`, unchanged).
- **Responses stored for 110 ms** (5,280 samples; the shortcut's cut-off was moved to 110 ms). The highest image order arriving within 110 ms is 16, so max_order 30 is not limiting. ILD stored at 5 ms (Hann) and at 20, 50 and 100 ms (rectangular from the onset, as in the ILD window spike). The 100 ms window is now exact.
- **Clearance:** the nearest source position is 0.45 m from a wall (the south wall, at 270°), which meets the 0.3 m minimum.
- **Cost:** 20.5 core-minutes (17.7 for the responses, 2.8 for the readings), 4.4 min wall-clock on 5 workers. Peak memory 1.0 GB per worker.

### Table checks (`analyze_ho4.py`, `results/ho4_tables.json`)

| Check | echo-free | T4 | **HO4** |
|---|---|---|---|
| AT4 | (echo-free only; not applicable to HO4) | | |
| **AT6 ITD**: cells within 1 sample of the same echo-free cell (pass ≥ 95%) | — | 100% (max 4.6 µs) | **100% (max 2.6 µs)** |
| AT6 ITD: cells on the wrong side by > 1 sample (pass: 0) | — | 0 | **0** |
| **AT6 ILD, 50 ms**: off-axis cell medians on the correct side (pass ≥ 99%, failures only within one turn of behind) | 100% | 99.67% (171°: 3, 189°: 2 cells) | **99.74% (171°: 2, 189°: 2 cells) — pass** |
| Readings on the wrong side, 50 ms | 0% | 0.65% | 0.73% |
| ILD at 90°, 5 ms / 50 ms (dB) | 12.45 / 11.88 | 12.42 / 6.87 | 12.41 / **6.53** |
| One turn from ahead, 5 ms / 50 ms (dB) | 3.56 / 3.50 | 3.55 / 1.79 | 3.55 / **1.66** |
| One turn from behind, 50 ms (dB) | 1.47 | 0.84 | 0.69 |
| Mean / max abs. cell difference from echo-free, 50 ms (dB) | 0 | 5.07 / 11.9 | **5.29 / 12.1** |
| Dead-ahead offset, 50 ms, median / max over headings (dB) | 0 / 0 | 0.31 / 1.36 | 0.23 / 1.21 |
| Burst scatter SD, 50 ms (dB, median cell) | 0.18 | 0.41 | 0.43 |
| ITD scatter SD (µs) | 1.5 | 1.7 | 1.7 |

- **HO4 is the most ILD-degraded room so far at 50 ms**: mean cell difference 5.29 dB, against T4 5.07, T3 4.80, T2 4.14, H2 3.86, H3 3.80, T1 3.03 and H1 2.06 (ILD window spike's values for the others). At 5 ms it matches echo-free like every room (0.09 dB mean difference).
- HO4's own 100 ms window, which is exact here: ILD at 90° 3.99 dB, side check 99.34% (failures only at 171°/189°), 1.3% of readings on the wrong side. The 20 ms window: 10.93 dB, 99.87%.

![ILD by direction](fig_ho4_ild.png)

### Hand-written rules (`run_rules.py`, `results/rules_tables.md`)

The ILD window spike's rule set at its 50 ms settings (edge ±1.0 dB, ρ 0.025), each room alone on the same 40,000 balanced test episodes (seed 20261116), so every difference is paired. The echo-free and T4 numbers reproduce the earlier spike exactly (largest difference 0.0 points).

| σ_ITD | Rule | echo-free | T4 | **HO4** | HO4 − T4 (± SE) | echo-free − HO4 (± SE) |
|---|---|---|---|---|---|---|
| 20 | check | 988.1 | 988.0 | 988.0 | −0.0 ± 0.0 | +0.1 ± 0.0 |
| 20 | both-cues | 988.7 | 987.3 | 987.2 | −0.1 ± 0.2 | +1.5 ± 0.2 |
| 20 | both-cues tie-break | 988.1 | 986.9 | 986.8 | −0.1 ± 0.2 | +1.2 ± 0.2 |
| 80 | check | 946.7 | 946.6 | 946.4 | −0.2 ± 0.1 | +0.3 ± 0.1 |
| 80 | **check + 2 (best rule)** | 960.4 | 960.1 | **960.4** | +0.4 ± 0.2 | −0.1 ± 0.1 |
| 80 | both-cues | 936.0 | 931.9 | 931.8 | −0.1 ± 0.9 | +4.1 ± 1.1 |
| 80 | both-cues tie-break | 946.9 | 937.8 | **936.1** | **−1.7 ± 0.4** | +10.8 ± 0.5 |
| 80 | both-cues tie-break + 2 | 960.5 | 953.1 | 951.9 | −1.2 ± 0.4 | +8.6 ± 0.5 |
| 80 | both-cues + 2 / + 4 | 676.9 / 706.3 | 670.8 / 639.9 | 672.5 / 641.2 | +1.7 ± 2.4 / +1.3 ± 2.5 | +4.4 / +65.1 |

- Rules that use only ITD score the same in every room. The best rule at σ 80 is still check + 2 (960.4 in HO4), so the "best rule" reference line stays flat across rooms.
- The ILD rules that behave sensibly do as well as or worse in HO4 than in T4 (tie-break −1.7 ± 0.4 at σ 80). The k = 2 and k = 4 both-cues rules collapse into timeouts (28–32%) in every room, so their room differences are noise. Both-cues + 2 at σ 20 is the one exception that favours HO4 (+1.5 ± 0.3).

### Throwaway learners (`run_learning.py`, `analyze_learning.py`, `results/learning_tables.md`)

The ILD window spike saved its Q tables rounded to 3 decimals, so its 32 50 ms main runs (B + ILD, Q-learning and SARSA, σ 20 and 80, seeds 0–7, trained on T1–T4) were **retrained exactly** and their Q tables saved at full precision (`.cache/oq22_ho4/learn/*.npz`). **Reproduction:** every retrained agent's echo-free and T4 score equals the earlier spike's to 0.0 points. Every validation curve is identical, and every Q table is within 0.0005 of the rounded one (the rounding). They were then scored on HO4 with no retraining, on the same 40,000 test episodes as echo-free and T4.

**Return, median [min–max] over 8 seeds; gaps are per-seed paired differences:**

| σ_ITD | Algo | echo-free | T4 | **HO4** | **HO4 − T4**, median [range] (seeds > 0) | **echo-free − HO4** (seeds > 0) | Listens echo-free / T4 / HO4 |
|---|---|---|---|---|---|---|---|
| 20 | Q | 988.1 [986.3–988.6] | 987.1 [985.5–988.4] | 986.8 [985.6–988.4] | +0.02 [−0.80, +0.30] (5/8) | +0.78 [+0.22, +2.05] (8/8) | 0.64 / 0.72 / 0.72 |
| 20 | SARSA | 988.1 [987.6–988.5] | 987.8 [985.3–988.3] | 987.7 [984.4–988.2] | −0.04 [−0.96, +0.26] (3/8) | +0.29 [+0.18, +3.79] (8/8) | 0.66 / 0.68 / 0.69 |
| 80 | Q | 968.5 [952.2–974.1] | 963.4 [951.0–968.2] | **962.7** [951.0–967.1] | **−0.66 [−1.77, −0.02] (0/8)** | **+5.58 [+1.26, +8.93] (8/8)** | 4.34 / 4.67 / 4.74 |
| 80 | SARSA | 972.6 [970.3–973.5] | 967.4 [963.7–968.0] | **966.6** [963.3–967.5] | **−0.58 [−1.16, −0.38] (0/8)** | **+6.04 [+5.31, +7.03] (8/8)** | 4.24 / 4.27 / 4.28 |

Within-seed paired SEs are about 0.25–0.4 points at σ 80 and 0.1–0.15 at σ 20.

- **HO4 is at least as hard as T4.** At σ 80 every seed of both algorithms scores lower in HO4 than in T4, by 0.6 points (median). That is small next to the 5–6 point echo-free gap, but consistent. At σ 20 HO4 and T4 tie.
- **Held-out drop (H4):** relative to the training rooms' hardest member, the drop is about 0.6 points at σ 80. Relative to echo-free it is about 6 points. *Inference:* the agents generalise to an unseen echoey room about as well as their training data allows. HO4 costs them what its acoustics predict (slightly more than T4) and nothing extra for being unseen. H4 is now tested on a room at the hard end, not only on easy rooms (HO1 0.22 s, HO2 0.55 s, HO3 0.41 s).
- Completion in HO4: 99.0% (Q) and 99.2% (SARSA) at σ 80; 99.9%+ at σ 20. H2's measure, turning before declaring when the first reading is centred, stays 99–100% (`results/learning_summary.json`).

## Timing (core-minutes; shared machine, load average about 14; upper bounds)

| Stage | Core-min | Wall-clock |
|---|---|---|
| Material search (60 random + 22 hand-made sets, RT60 at order 60) | 2.7 | 1 min |
| HO4 table (`build_ho4.py`, 5 workers) | 20.5 | 4.4 min |
| Table checks (`analyze_ho4.py`) | 0.3 | 20 s |
| Part A, OQ22 (`part_a_frontback.py`, one process) | 0.05 | 3 s |
| Rules (`run_rules.py`) | 1.4 | 30 s |
| Learners: 32 retrained runs + HO4 scoring (`run_learning.py`) | 13.4 | 3 min |
| `check.py` | 0.1 | 7 s |
| **Total** | **about 39** | **about 10 min of compute** |

Within the 1 core-hour budget; nothing was cut.

## Spec feedback

1. **OQ22 can close as "passes".** Suggested wording for §4.12 "Front/back from one reading": *"With the 50 ms ILD window, one continuous ITD + ILD reading tells front from back 78% of the time at base noise on the training mix (79–87% per room; 81.4% at 5 ms); binned, 53%. Dead ahead against dead behind stays at 50–52%. Near the side (72°/108°, 81°/99°) one reading settles it 99% of the time through ITD."* Also name the classifier and the 19 pairs, as this spike's Method does.
2. **The ILD front/back hint now depends on the room.** With the ±1.0 dB edge, one turn from behind reads "centre" in the echoey rooms (0.7–0.8 dB) but "left/right" echo-free (1.47 dB). The binned ±9° pair is 74% in the training mix and 59% echo-free. H2's "turns less where the level cue settles it" should be analysed per room, or the spec should say the ±9° starts are only partly settled.
3. **A non-tabular reader of the echo-free 50 ms ILD could nearly settle the ±9° and ±18° starts from one reading** (98–100%), because the 50 ms ILD is so steady there (0.18 dB SD). This does not affect tabular agents. It matters only if a later stretch goal uses continuous readings.
4. **HO4's row for §4.2:** floor and ceiling `microperforated_glass_sheets`, west and east `carpet_soft_10mm`, south `carpet_soft_10mm`, north `ceiling_metal_panel`; RT60 0.71 s. Its octave profile is unlike T4's (longest at 4–8 kHz, not 500 Hz–1 kHz), which is worth one sentence: same RT60, different kind of echo.
5. **The "materials not used in training" rule nearly runs out.** After the 24 materials in T1–T4 and HO1–HO3, only about five named materials with mid-band absorption of 0.1–0.35 remain, and most sets built from them either flutter (two hard parallel walls, over 0.8 s) or stay under 0.6 s. Any further room needs a single absorption value (`inverse_sabine`), or the rule has to be relaxed to "not the same set".
6. **AT6 ILD wording works as written for HO4.** Note that failures sit at 171°/189° in every echoey room (T4 5 cells, HO4 4). With 110 ms stored, HO4's 100 ms window gives 99.34%, which would still pass. The spike also confirms the 110 ms storage costs little: about 1.3× the images, and the build was 20.5 against the pilot's about 17 core-minutes.
7. **Evaluation per room, on the same episodes (D20 wording in §4.8)** made the HO4 − T4 gap of 0.6 points detectable, at 8/8 seeds against a within-seed SE of about 0.3. Keep that design for E3.
8. **R2 (save every policy):** the earlier spike's 3-decimal Q tables could not be reused, which forced a retrain. Saving at full precision (here as `.npz` float64) should be part of the spec's file contract.
9. **Room description beyond RT60 (ILD window feedback item 7) holds again.** HO4 and T4 have the same RT60 but different 50 ms ILD loss (5.29 against 5.07 dB). Reporting each room's 50 ms ILD at 90° next to its RT60 would rank rooms more faithfully.

## Limits

- One classifier (the pilot's nearest mean); a better one could do somewhat better on continuous readings. The binned result uses the class-count rule on bin codes, as the pilot did.
- One HO4 room, one source distance (1.75 m), white noise only. HO4 was picked partly for having three materials. The two-material sets nearby (0.74 s) would likely behave similarly (*inference*).
- The learners are throwaway and were not retuned. 8 seeds per cell; one Q seed at σ 80 is weak in every room (about 951), as in the earlier spike.
- The HO4 − T4 gap is small (0.6 points). It is consistent across seeds, but too small to read as a difference in kind.

## Reproduce (from the repo root; about 10 minutes on 5 workers)

```
.venv/bin/python spikes/oq22_ho4/room_search_ho4.py 60 4        # random material search, ~30 s
.venv/bin/python spikes/oq22_ho4/room_hand_ho4.py               # hand-made sets, ~30 s
.venv/bin/python spikes/oq22_ho4/measure_rt60.py c43            # choose HO4 -> results/ho4_choice.json
.venv/bin/python spikes/oq22_ho4/build_ho4.py --workers 5       # HO4 table, ~5 min
.venv/bin/python spikes/oq22_ho4/analyze_ho4.py                 # AT6 and ILD checks, figure
.venv/bin/python spikes/oq22_ho4/part_a_frontback.py            # OQ22, ~5 s
.venv/bin/python spikes/oq22_ho4/run_rules.py --workers 5       # rules, ~30 s
.venv/bin/python spikes/oq22_ho4/run_learning.py --workers 5    # 32 runs, ~3 min
.venv/bin/python spikes/oq22_ho4/analyze_learning.py
.venv/bin/python spikes/oq22_ho4/check.py                       # ~7 s, all asserts pass
```

Versions: Python 3.12, numpy, scipy, pyroomacoustics 0.10.1 from `.venv`; nothing was installed.

## Files

| File | What it does |
|---|---|
| `common_o.py` | Paths, loaders for the pilot, ILD window and HO4 tables, HO4's materials, the 5 ms and 50 ms settings |
| `part_a_frontback.py` | OQ22 → `results/oq22_summary.json`, `results/oq22_tables.md`, `fig_oq22_by_pair.png` |
| `room_search_ho4.py`, `room_hand_ho4.py`, `measure_rt60.py` | HO4 material search and RT60 → `results/room_search_ho4.json`, `room_hand_ho4.json`, `ho4_choice.json` |
| `build_ho4.py` | HO4 table → `.cache/oq22_ho4/table_HO4.npz`, `results/build_ho4.json` |
| `analyze_ho4.py` | AT6 and ILD checks → `results/ho4_tables.json`, `fig_ho4_ild.png` |
| `run_rules.py` | Rules on echo-free, T4 and HO4 → `results/rules_summary.json`, `results/rules_tables.md` |
| `run_learning.py`, `analyze_learning.py` | 32 retrained runs scored on HO4 → `.cache/oq22_ho4/learn/*.json` and `*.npz` (full-precision Q), `results/learning_summary.json`, `results/learning_tables.md` |
| `scaffold/` | Copied unchanged from `spikes/ild_window/scaffold/`; no learning code |
| `throwaway_algorithms/` | Throwaway Q-learning and SARSA (copied unchanged), with a README marking it throwaway |
| `check.py` | Re-verifies OQ22, HO4's materials, RT60, clearance, cells, AT6, one rule and one learner (~7 s) |

Cache (`.cache/oq22_ho4/`, 147 MB): the HO4 table with its 110 ms responses, per-heading parts, per-run learning JSONs and Q tables, logs.
