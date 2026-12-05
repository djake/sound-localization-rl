# Spike: a longer loudness (ILD) window, timing (ITD) kept at 5 ms

**Date:** 2026-12-05 · **Status:** throwaway follow-up to `spikes/head_ild_pilot/`, not project code. All code is AI-written; the learning rules in `throwaway_algorithms/` are throwaway (D24). No tables were rebuilt and nothing outside `spikes/ild_window/` and `.cache/ild_window/` was written.

## So what (plain language)

- **Yes: with a longer loudness window the rooms differ, and the echoier rooms are harder.** At 50 ms the loudness difference at 90° is 11.9 dB in the echo-free room and 6.9 dB in T4, the most echoey room. Across the 7 rooms, the loss lines up with measured echoiness (RT60; rank correlation 0.93). The 5 ms window still shows no difference.
- **For agents, the effect is real but modest, and it shows up only at high noise.** At σ_ITD = 80 µs, agents trained on T1–T4 with a 50 ms ILD score **972.6 echo-free → 967.4 in T4** (SARSA, median of 8 seeds; Q: 968.5 → 963.4). The paired gap is +5.3 points, it is positive in every seed, and the room order follows RT60 (rank correlation −0.96). At σ 20 the gap is under 1 point. For scale, adding ILD to the state was worth about 10 points at σ 80 in the pilot.
- **Learning is also harder in an echoey room, not just scoring.** Trained and tested in T4 alone, agents finish about 10 points below agents trained and tested echo-free (SARSA, σ 80: 965.0 against 975.6). They are about 15 points behind at 50k episodes (949.5 against 964.5). Agents trained echo-free transfer badly to T4 (956.7).
- **Recommended: ILD over a 50 ms rectangular window from the detected onset; ITD stays on the 5 ms Hann window. Centre-bin edges ±1.0 dB; noise σ_ILD = 0.025 dB per µs of σ_ITD (0.5 dB at 20 µs).** 100 ms gives a somewhat bigger room effect (+7.2 points), but it makes ILD unreliable near behind (1% of readings on the wrong side in T4) and makes Q-learning less stable.
- **The stored 100 ms responses are long enough.** Truncation shifts the 100 ms ILD by at most 0.006 dB in any cell. The 20 and 50 ms windows never touch the cut-off.
- **The materials are worth keeping, but not worth expanding.** They now produce a graded difficulty at zero extra cost, because the tables already exist. If the team wants a bigger spread, single-value absorption tables are about 3× cheaper (about 5–6 against 17 core-minutes) and should give the same effect per unit of RT60 (*inference*). A farther source is the strongest geometry lever (*inference*).
- **The hand-written rules barely care.** The best rule at σ 80 is still check + 2, which uses ITD only, so it scores the same everywhere (960.1–960.4). The ILD rules lose 3.5–16 points in T4 at σ 80, depending on rule and window.

**Measured against inferred.** Every number below was measured. Text marked *inference* is my interpretation.

## Method

- **Inputs:** the pilot's 8 tables (`.cache/head_ild_pilot/table_*.npz`, read-only). They hold the 40 × 40 × 2 head responses (the first 100 ms from emission, 48 kHz) and the stored `itd_us` and `ild_db` (5 ms Hann).
- **Bursts:** the pilot's per-cell generator (seed 138, spawn key (table, heading, source)), 200 bursts of 50 ms. Burst k is the **same burst** behind the stored `itd_us[..., k]`, so ITD and ILD stay paired per burst, as the pilot's spec feedback item 4 requires. Each burst is convolved with the left and right responses once (full length).
- **Onset:** the pilot's detector, per burst, on the first 100 ms: combined 0.5 ms level at 10% of its maximum, minus 0.5 ms. Onsets fall between samples 293 and 372 (6.1–7.8 ms).
- **Windows:** ILD = 10·log10(E_left/E_right) over the **rectangular** window [onset, onset + W), all frequencies, W = 20, 50 or 100 ms. Rectangular was chosen because a Hann window that long would give the direct sound almost no weight. The 5 ms baseline is the stored `ild_db`. My pipeline recomputes it to within 4 × 10⁻¹² dB of the stored values (8 tables, every reading). **ITD is the stored `itd_us`, unchanged** (checked bit for bit in `check.py`).
- **Everything else is as in the pilot:** the environment, seeding, Option B / BI states, rules, learner settings (400k episodes, Q₀ 1000, α 0.01→0.001 and ε 0.1→0.01 over 200k), reward 1000, and test seed 20261116 with 40,000 balanced episodes. **Every room is evaluated alone on the same 40,000 episodes**, so room-to-room differences are paired.
- **Noise and bins per window:** I used the revised values below (§3) in the rules and learners. The 5 ms baseline uses the pilot's 2.0 dB and 0.04 dB/µs.

## 1. Rooms against echo-free (cell medians; `results/windows_summary.json`)

| Room (RT60 0.5–4 kHz) | ILD at 90°: 5 ms / 20 / 50 / 100 ms (dB) | Mean abs. cell difference from echo-free: 5 / 20 / 50 / 100 | Max abs. cell difference: 5 / 20 / 50 / 100 | One turn from ahead: 5 / 20 / 50 / 100 |
|---|---|---|---|---|
| echo-free (0) | 12.45 / 12.02 / 11.88 / 11.80 | 0 | 0 | 3.56 / 3.52 / 3.50 / 3.49 |
| T1 (0.19 s) | 12.45 / 11.76 / 9.44 / 8.15 | 0.08 / 1.21 / 3.03 / 3.96 | 0.47 / 4.8 / 8.1 / 9.7 | 3.55 / 2.90 / 2.51 / 2.26 |
| H1 (0.22 s) | 12.46 / 11.47 / 10.25 / 9.52 | 0.08 / 0.96 / 2.06 / 2.67 | 0.56 / 3.7 / 6.4 / 7.6 | 3.55 / 3.23 / 2.99 / 2.83 |
| H3 (0.41 s, smaller room) | 12.45 / 11.21 / 8.63 / 7.24 | 0.10 / 1.86 / 3.80 / 4.79 | 0.54 / 6.1 / 10.1 / 11.7 | 3.55 / 2.71 / 2.23 / 1.94 |
| T2 (0.41 s) | 12.41 / 11.20 / 8.08 / 6.22 | 0.09 / 1.71 / 4.14 / 5.44 | 0.58 / 6.1 / 10.3 / 12.3 | 3.56 / 2.78 / 2.12 / 1.71 |
| H2 (0.55 s) | 12.43 / 11.38 / 8.49 / 6.70 | 0.09 / 1.64 / 3.86 / 5.07 | 0.62 / 5.6 / 9.9 / 11.7 | 3.56 / 2.71 / 2.12 / 1.78 |
| T3 (0.60 s) | 12.40 / 11.04 / 7.25 / 4.99 | 0.09 / 1.96 / 4.80 / 6.33 | 0.62 / 6.6 / 11.4 / 13.6 | 3.55 / 2.67 / 1.91 / 1.37 |
| T4 (0.72 s) | 12.42 / 10.91 / 6.87 / 4.53 | 0.08 / 2.09 / 5.07 / 6.68 | 0.56 / 6.9 / 11.9 / 14.1 | 3.55 / 2.63 / 1.79 / 1.22 |
| Rank correlation (RT60, mean difference), 7 rooms | | 0.43 / 0.82 / **0.93** / **0.93** | | |

![ILD by window](fig_ild_by_window.png)
![ILD loss vs RT60](fig_ild_loss_vs_rt60.png)

- **Echoier rooms differ more** once the window is 50 ms or longer. The mean shift at 90°/270° is symmetric (for example T4 at 50 ms: −5.06 / +4.99 dB). The order is not perfect: **T1 (0.19 s) loses more than H1 (0.22 s)** at every window. *Inference:* the early reflections from T1's chipboard floor matter, and RT60 alone does not describe a room's effect on ILD.
- **The room also adds a heading-dependent offset straight ahead.** At 50 ms a source dead ahead reads up to 1.36 dB (T4) instead of 0 for some headings (median 0.31 dB). The head is not in the middle of the room, so the echoes are not symmetric. This is a second way the echoey rooms are harder: "centred" is less clean.
- **Burst-to-burst scatter at σ = 0 (median SD per cell):** 5 ms 0.87 dB in every room; 20 ms 0.29 dB echo-free and 0.49–0.63 dB in rooms; 50 ms 0.18 dB and 0.34–0.42 dB; 100 ms 0.18 dB and 0.28–0.33 dB. Longer windows cut the scatter by half or more, and echoes add some back.

## 2. AT5-style side check (sign of every off-axis cell median; sources on the left must be positive)

| Window | Cells correct, per room | Failing directions (cells out of 40 headings) | Readings on the wrong side |
|---|---|---|---|
| 5 ms | **100% in all 8** | none | ≤ 0.001% |
| 20 ms | 99.93–100% | 189° only, 1 cell in each of T1, T2, H2, T3, T4 | 0.07–0.27% (rooms), 0.005% H1 |
| 50 ms | 99.61–100% (T3 99.61, T4 99.67, T2 99.80) | 171°/189°: T3 6, T4 5, T2 3, T1 and H2 1 | up to 0.65% (T4) |
| 100 ms | 99.21–100% (T4 99.21, T3 99.34) | 171°/189°: T4 12, T3 10, T2 6 | up to 1.0% (T4) |

Every failure is **one turn from directly behind**, where the ILD is only 0.5–1.5 dB to begin with. Echo-free and H1 pass 100% at every window. Side information everywhere else stays perfect.

## 3. Bins and noise (one edge set for all rooms)

The pilot's rules, applied per window: centre edge = half the training-room mean one-turn ILD, rounded to 0.25 dB; σ_ILD ratio = training-room mean one-turn ILD ÷ 85.9 µs (ITD's one-turn value, unchanged), rounded to 0.005.

| Window | Training-room mean one-turn ILD | **Centre edge** | **σ_ILD ratio** (σ_ILD at σ_ITD 20 / 80) |
|---|---|---|---|
| 5 ms (pilot) | 3.55 dB | ±2.0 dB | 0.04 dB/µs (0.8 / 3.2 dB) |
| 20 ms | 2.74 dB | ±1.25 dB | 0.03 dB/µs (0.6 / 2.4 dB) |
| **50 ms** | 2.08 dB | **±1.0 dB** | **0.025 dB/µs (0.5 / 2.0 dB)** |
| 100 ms | 1.64 dB | ±0.75 dB | 0.02 dB/µs (0.4 / 1.6 dB) |

Bin hit rates at 50 ms, edge ±1.0 dB (σ 0 / σ 20):

| Room | Dead ahead reads "centre" | One turn off reads the correct side | Dead behind reads "centre" |
|---|---|---|---|
| echo-free | 100% / 95% | 100% / 100% | 100% / 95% |
| T1 | 99% / 90% | 100% / 99% | 95% / 86% |
| H1 | 100% / 92% | 100% / 100% | 99% / 90% |
| T2 / H2 / H3 | 95–99% / 84–89% | 98–100% / 94–97% | 91–93% / 81–83% |
| T3 / T4 | 93% / 82% | 95% / 89% and 93% / 86% | 89% / 79% |

**Keeping the pilot's ±2 dB edge with a long window would not work.** At 50 ms, one turn off in T4 would read the correct side only 43% of the time at σ 20 (T3 47%), against 97% echo-free. The edge has to shrink with the window. Even at ±1.0 dB, T3/T4 already misread dead ahead 7% of the time at σ 0, because of the room offset in §1. That is part of what makes them harder; a single edge cannot remove it.

## 4. Truncation of the stored 100 ms responses

- **20 and 50 ms: unaffected.** The latest window end is sample 1,332 (20 ms) and 2,772 (50 ms), against 4,800 stored. A received sample at time t depends only on the response up to t, so these windows never use anything past 100 ms.
- **100 ms: the window ends at up to sample 5,172 (107.8 ms), so its last ≤ 7.8 ms are missing a little energy.** I computed the expected window energy for white noise (sum over window samples of the response energy that the 50 ms burst overlaps), with the response as stored and with a tail added beyond 100 ms. The tail was either (a) held flat at the mean level of the last 10 ms, an upper bound, or (b) decaying at the room's broadband T30. **The largest ILD change in any cell of any room is 0.006 dB (T4; T3 0.005; T1 and H1 0.0004).** The missing energy is at most 0.19% of the window. The last 10 ms hold −18.7 dB (T4) to −38 dB (H1) of the stored response's energy (median). **Verdict: the 100 ms numbers can be trusted.** That is not the reason to avoid 100 ms (see §7).

## 5. Hand-written rules per room (`results/rules_tables.md`; 40,000 episodes per room, the same episodes in every room)

Return at reward 1000. ITD-only rules do not depend on the window.

| σ_ITD | Rule (window) | echo-free | T1 | H1 | H3 | T2 | H2 | T3 | T4 |
|---|---|---|---|---|---|---|---|---|---|
| 20 | check / check + 2 (any) | 988.1 / 987.8 | 988.0 / 987.8 | 988.1 / 987.8 | 988.1 / 987.8 | 988.0 / 987.8 | 988.1 / 987.8 | 988.0 / 987.8 | 988.0 / 987.8 |
| 20 | both-cues (5 ms) | 988.6 | 988.5 | 988.5 | 988.5 | 988.5 | 988.6 | 988.6 | 988.5 |
| 20 | both-cues (50 ms) | 988.7 | 988.3 | 988.6 | 988.1 | 987.9 | 987.9 | 987.3 | 987.3 |
| 20 | both-cues (100 ms) | 988.7 | 988.0 | 988.5 | 987.7 | 987.2 | 987.4 | 986.3 | 986.1 |
| 80 | check / **check + 2** (any) | 946.7 / **960.4** | 946.7 / 960.3 | 946.8 / 960.3 | 946.8 / 960.4 | 946.8 / 960.1 | 946.6 / 960.3 | 946.6 / 960.4 | 946.6 / 960.1 |
| 80 | both-cues (5 / 20 / 50 / 100 ms) | 951.5 / 941.2 / 936.0 / 925.7 | 950.9 / 939.8 / 936.1 / 927.8 | 951.7 / 941.9 / 937.3 / 925.5 | 951.4 / 939.2 / 935.5 / 928.8 | 951.2 / 939.7 / 934.3 / 926.4 | 951.3 / 939.6 / 934.6 / 927.2 | 951.4 / 938.7 / 932.7 / 924.7 | 951.2 / 937.7 / 931.9 / 922.9 |
| 80 | both-cues tie-break (5 / 20 / 50 / 100 ms) | 942.5 / 945.2 / 946.9 / 948.7 | 942.3 / 942.6 / 942.4 / 942.5 | 942.5 / 944.1 / 944.2 / 945.6 | 942.4 / 942.8 / 941.4 / 941.6 | 942.3 / 941.6 / 940.1 / 938.3 | 942.2 / 942.2 / 940.3 / 939.6 | 942.7 / 942.2 / 938.6 / 934.4 | 942.2 / 941.7 / 937.8 / 932.6 |

- **ILD rules now get worse with echoiness**, in RT60 order. The paired T4 − echo-free gap at σ 20 is −1.4 ± 0.1 (both-cues, 50 ms) and −2.6 ± 0.2 (100 ms). At σ 80, tie-break loses 9.1 (50 ms) and 16.1 (100 ms) points.
- **The best rule does not change.** At σ 80 it is check + 2 (ITD only) at 960.1–960.4 in every room. At 50 and 100 ms echo-free, tie-break + 2 edges it (960.5 / 961.5). A team that scores agents against "the best rule" will therefore see a flat reference line across rooms.
- **Both-cues gets worse at σ 80 as the window grows**, in every room (951 → 936 → 926). It declares only when ILD reads centred. With the revised edge, the edge-to-noise ratio falls from 0.63 (5 ms) to 0.47 (100 ms), so it oscillates more. *Inference:* this comes from the rule's design and the rounding of edge and ratio, not from the rooms.

## 6. Throwaway learners per room (`results/learning_tables.md`; 8 seeds; trained on T1–T4 mixed)

Plain **B** (ITD only) is the pilot's 8 agents (seeds 0–7) re-evaluated per room from their saved Q tables. **BI 5 ms** is the same for BI. **BI 20/50/100 ms** were trained here (96 runs).

**σ_ITD = 80 µs, return, median [min–max] of 8 seeds:**

| State, window | Algo | echo-free | T1 | H1 | H3 | T2 | H2 | T3 | T4 | Paired echo-free − T4 (median) | Rank corr. with RT60 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B (any) | Q | 960.3 | 960.2 | 960.3 | 960.2 | 960.2 | 960.2 | 960.3 | 960.3 | 0.0 | — |
| B (any) | SARSA | 960.6 | 960.4 | 960.5 | 960.5 | 960.5 | 960.5 | 960.6 | 960.6 | 0.0 | — |
| BI 5 ms | Q / SARSA | 969.4 / 970.7 | 969.3 / 970.6 | 969.5 / 970.5 | 969.2 / 970.6 | 969.1 / 970.5 | 969.1 / 970.5 | 969.2 / 970.4 | 969.3 / 970.5 | 0.0 / +0.1 | — |
| BI 20 ms | Q | 972.1 [845–974] | 970.6 | 971.5 | 970.0 | 969.8 | 969.6 | 969.2 | 969.1 [846–971] | +3.0 | −0.96 |
| BI 20 ms | SARSA | 972.8 [971.1–974.8] | 971.4 | 972.3 | 970.7 | 970.7 | 970.7 | 970.3 | 970.2 [968.7–971.6] | +2.7 | −0.86 |
| **BI 50 ms** | Q | 968.5 [952–974] | 966.3 | 967.8 | 966.1 | 965.0 | 965.1 | 964.2 | 963.4 [951–968] | **+5.2** | −0.93 |
| **BI 50 ms** | SARSA | **972.6** [970.3–973.5] | 970.4 | 971.8 | 969.5 | 969.2 | 969.2 | 967.9 | **967.4** [963.7–968.0] | **+5.3** (all 8 seeds 4.6–6.6) | **−0.96** |
| BI 100 ms | Q | 970.0 [933–973] | 966.9 | 969.0 | 965.7 | 964.8 | 965.0 | 962.6 | 961.7 [930–966] | +6.6 | −0.93 |
| BI 100 ms | SARSA | 973.2 [958–975] | 971.0 | 972.6 | 970.1 | 969.2 | 969.5 | 967.1 | 966.0 [957–967] | +7.2 | −0.93 |

**σ_ITD = 20 µs:** every cell lies between 987.0 and 988.4 (medians). The echo-free − T4 gap is +0.2 to +0.9 points with a long ILD window and 0.0 for B and BI 5 ms. Paired SEs are about 0.1, so the small gap is real but too small to matter.

**Mean listens per episode (median), σ 80:** B 5.38 (Q) / 4.21 (SARSA), the same in every room. BI 50 ms Q 4.34 echo-free → 4.67 T4. BI 100 ms Q 4.72 → 5.26. SARSA is flat (4.2–4.5). At σ 20 everything is 0.5–0.8, with Q rising slightly in echoey rooms (BI 50 ms: 0.64 → 0.72). *Inference:* the Q agents listen a little more where ILD is weaker. The main cost of an echoey room is more one-step-off declarations, not more listening (completion 99.5% → 99.3%).

![Learning by room](fig_learning_by_room.png)

- **Rooms now differ, in RT60 order, for every long window, at σ 80.** The gap grows with window length: about 3, 5 and 7 points for 20, 50 and 100 ms. H1 is the easiest room and T4 the hardest.
- **A longer window helps in quiet rooms and hurts in echoey ones.** At σ 80, BI 20 ms beats BI 5 ms by 1–2 points in the quieter rooms (less scatter) and ties it in T3/T4. BI 50 and 100 ms match or beat 5 ms echo-free but lose 3–8 points to it in T4 (SARSA 3.1 / 4.5, Q 5.9 / 7.6). Every BI variant still beats plain B by 3–13 points in every room.
- **H2 still holds** (turns before declaring when the first reading is centred: 99–100% median in every room and window). **H3 still holds** (listens ×6–8 from σ 20 to 80).
- **Stability:** Q-learning collapsed in some seeds: 1 seed at 20 ms, σ 80 (845), and at 100 ms 1 seed at σ 20 (862 echo-free) and 1 at σ 80 (930–933). One SARSA seed at 20 ms, σ 20 was weak (970–983). SARSA at 50 ms had no outliers at either σ (min 963.7 at σ 80). That is one reason to prefer 50 ms.

### Check run: trained on echo-free only or T4 only (50 ms; 8 seeds × 2 rooms × 2 σ × 2 algorithms = 64 runs)

The brief said 32 runs, but its own product (2 × 2 × 2 × 8) is 64; all 64 were run.

| σ | Algo | Trained on | Score echo-free | Score T4 | Validation at 50k / 100k (training room) |
|---|---|---|---|---|---|
| 80 | SARSA | echo-free | **975.6** [973.6–977.7] | 956.7 [951.1–965.9] | 964.5 / 974.3 |
| 80 | SARSA | T4 | 970.1 [951.1–974.0] | **965.0** [951.4–969.1] | 949.5 / 961.3 |
| 80 | Q | echo-free | **973.3** [839–977] | 958.5 [833–967] | 952.8 / 968.9 |
| 80 | Q | T4 | 965.9 [761–976] | **962.4** [784–968] | 938.9 / 959.3 |
| 20 | SARSA | echo-free | 988.7 | 987.3 | 988.0 / 988.6 |
| 20 | SARSA | T4 | 988.2 | 987.7 | 985.6 / 987.8 |

- **Yes, the echoey room makes learning harder.** In its own room, a T4 agent ends 10.6 (SARSA) and 10.9 (Q) points below an echo-free agent. It is 15 points behind at 50k and 13 behind at 100k. Episodes to come within 2 points of its own final were similar (SARSA 102.5k against 85k; Q 75k against 80k). So it learns at about the same speed but toward a lower ceiling.
- **Transfer is lopsided.** Echo-free agents drop 19 points (SARSA) when moved to T4. T4 agents moved to echo-free score 970.1, 5.5 below the echo-free specialist but 5 above their own T4 score. Agents trained on the T1–T4 mix score 967.4 in T4, no worse than T4 specialists (965.0). *Inference:* mixed-room training is the right default, and the held-out-room test (H4) is no longer trivial.
- At σ 20 every difference is about 1 point.

## 7. Recommendation

**Window: 50 ms rectangular for ILD, from the detected onset; 5 ms Hann for ITD. Edge ±1.0 dB; σ_ILD = 0.025 dB/µs × σ_ITD.**

- 50 ms is the shortest window that makes rooms clearly differ (σ 80 gap 5.3 points, rank correlation −0.96, positive in all 8 SARSA seeds). It equals the burst length, so the window covers the whole direct sound and needs no tail extrapolation.
- 20 ms is a reasonable fallback. The gap is smaller (about 3 points), but it gives the best absolute scores (less scatter than 5 ms, and less echo than 50 ms).
- 100 ms gives a larger gap (7 points) but costs more in other ways. Wrong-side ILD reaches 1% of readings in T4, more cells fail the side check (99.2%), the ±0.75 dB edge is tight, and Q-learning is less stable. *Inference:* most of its extra effect comes from the 50 ms after the burst has ended, which is pure echo.

**Are varying wall materials worth it?** **Keep the 7 material rooms.** With a 50 ms window they now produce a graded, RT60-ordered difficulty, and they cost nothing more, because the tables exist and new ILD windows cost about 1.5 core-minutes per table. **Do not invest in more material rooms.** The effect is modest: about 5 points at σ 80 and under 1 point at σ 20, against the 10 points ILD itself is worth. RT60 explains most of it, so frequency-dependent materials are not needed for it.

**Cheaper or stronger levers, estimates only (nothing below was built):**

| Option | Cost per table (from the pilot's timings) | Likely effect on the 50 ms ILD (*inference*) |
|---|---|---|
| (a) Single-value absorption with RT60 targets (inverse Sabine, the original spec) | about 5–6 core-min (head table with flat absorption, spec §4.12 / follow-up spike), against 17 with materials; a 7-room set plus echo-free is about 45 core-min against 122 | About the same as materials at the same mid-band RT60, because ILD loss tracks RT60 (rank correlation 0.93). Flat absorption does not show the low-frequency "flutter" the pilot hit, so RT60 targets are easier to hit. Loses some realism (frequency colouring) that the agent cannot see in a broadband ILD anyway. |
| (b1) Farther source (for example 3 m instead of 1.75 m, in a room of 8 × 6 × 3 m or larger) | about the same or less (a larger room has fewer images within 100 ms); every table, echo-free included, must be rebuilt (about 2 core-hours with materials, 45 min single-value) | **The strongest lever.** Direct energy falls by about 4.7 dB while reverberant energy stays the same, so the ILD loss in a given room should grow substantially. It may also start to touch the 5 ms window. |
| (b2) Closer wall (head about 0.5 m from a wall) | about 17 core-min (materials) or 6 (single-value) per table | Asymmetric early reflections. A larger dead-ahead offset (the §1 mechanism) and a side-dependent ILD bias, possibly visible even at 5 ms. The pilot's H3 had a source 0.35 m from a wall and the 5 ms window still matched echo-free within 0.5 dB, so the effect is mostly in the long window. |
| (b3) Smaller room | about 24.5 core-min per table (H3: more images within 100 ms) | Weak. H3 (5.2 × 4.4 × 2.7 m, 0.41 s) lost *less* ILD than T2 (6 × 5 × 3 m, 0.41 s): 3.3 against 3.9 dB at 90°, 50 ms. Size alone does not make the room harder. |

## 8. Timing (core-minutes, on a shared machine with load average about 18; upper bounds)

| Stage | Core-minutes | Wall-clock (5 workers) |
|---|---|---|
| Stage 1: window ILDs + truncation analysis, 8 tables (`build_windows.py`) | 12.2 (about 1.5 per table) | 2.6 min |
| Stage 2: table analysis and figures (`analyze_windows.py`) | about 0.5 | 0.5 min |
| Stage 3: rules, 4 windows × 8 rooms × 2 σ (`run_rules.py`) | 8.7 | 1.9 min |
| Stage 4a: main learning grid, 96 runs (about 34 s each) | 53.9 | 11 min |
| Stage 4b: re-evaluation of the pilot's B and BI agents, 64 runs | 13.4 | 2.8 min |
| Stage 4c: check run, 64 runs | 25.5 | 5 min |
| `check.py` | 0.7 | 40 s |
| **Total** | **about 115 (1.9 core-hours)** | about 25 min of compute |

## 9. Spec feedback

1. **The cue definition must name each cue's window separately.** "One early window for both cues" no longer holds. State the shape (rectangular for ILD here, Hann for ITD), the start (the detected onset), the length, and the frequency band, and write them into the table metadata.
2. **Store the raw responses in every table, as the pilot did.** That made this spike a 12 core-minute recompute instead of a 2-hour rebuild. Note: a window of W ms needs the response stored to onset + W. For 100 ms windows, store about 110 ms to be exact. The cost is negligible with the 100 ms shortcut (move the cut-off).
3. **ILD bins and the noise scale depend on the window.** The spec should derive them (edge = half the training-room mean one-turn ILD; ratio = one-turn ILD ÷ one-turn ITD) rather than fix ±2 dB and 0.04. At 50 ms: ±1.0 dB and 0.025 dB/µs.
4. **AT6-style ILD ("rooms within 1 dB of echo-free") fails by design** with a long window, because the rooms are now meant to differ. Replace it with the sign check: at least 99% of off-axis cell medians on the correct side, failures only within one turn of directly behind. Add an echo-free / room ILD *ratio* sanity range instead of a tolerance.
5. **"Dead ahead reads centre" is no longer exact in echoey rooms** (offsets up to 1.4 dB at 50 ms). Any acceptance test or analysis that assumes ILD ≈ 0 at 0° must be per-room, or accept this.
6. **H4 and E3 are no longer trivial.** Expect held-out drops of a few points at σ 80. H1 is easier than every training room, so a held-out set should include an echoey room (for example ≥ 0.6 s).
7. **Describe rooms by more than RT60.** T1 (0.19 s) is harder than H1 (0.22 s). Report the measured ILD loss at 90° (or a direct-to-reverberant ratio) for each room alongside RT60.
8. **Evaluation per room.** The harness should evaluate each room alone, echo-free included, on the same episode seeds, so room differences are paired. The pilot's "one room per block of 40" mixes rooms within one score.
9. **Save Q tables at full precision.** The pilot rounded to 2 decimals. Re-evaluating rounded tables shifts greedy returns by a median of 0.07 points but up to 8.6 points in one seed, because near-ties break differently.
10. **Draft (b), front/back from one reading, was not re-run** for long windows; it may change because ILD near the side shrinks. It needs re-checking if the 50 ms window is adopted.
11. **The both-cues rule depends on the edge and noise rounding.** Its σ 80 score falls 951 → 936 from 5 to 50 ms because the edge-to-noise ratio drops from 0.63 to 0.50. If it stays as a baseline, fix that ratio rather than rounding edge and ratio separately.

## Limits

- One sound (50 ms white noise), one source distance (1.75 m), the pilot's 7 rooms. σ_ITD was run at 20 and 80 only.
- Learners are throwaway and were not retuned; Q-learning collapsed in some seeds (§6). The medians are robust to this, but the min–max ranges are not.
- The plain-B and BI 5 ms rows come from the pilot's 2-decimal Q tables (see spec item 9). They are internally consistent across rooms; their absolute values sit up to about 0.5 points above the pilot's own figures (median 0.07).
- Edge and noise ratio were changed together per window, so the window comparisons for the ILD rules mix two effects. The room comparisons *within* a window are clean, because they use the same episodes and settings.
- Front/back check (b) and AT4 were not re-run.

## Reproduce (from the repo root; about 25 minutes on 5 workers)

```
.venv/bin/python spikes/ild_window/build_windows.py --workers 5        # window ILDs -> .cache/ild_window/ild_*.npz
.venv/bin/python spikes/ild_window/analyze_windows.py                  # results/windows_summary.json, 2 figures
.venv/bin/python spikes/ild_window/run_rules.py --workers 5            # results/rules_summary.json
.venv/bin/python spikes/ild_window/analyze_rules.py                    # results/rules_tables.md
.venv/bin/python spikes/ild_window/run_learning.py main --workers 5    # 96 runs
.venv/bin/python spikes/ild_window/run_learning.py reeval --workers 5  # pilot B / BI per room
.venv/bin/python spikes/ild_window/run_learning.py check --window w50 --workers 5
.venv/bin/python spikes/ild_window/analyze_learning.py                 # learning_summary.json, learning_tables.md, figure
.venv/bin/python spikes/ild_window/check.py                            # about 40 s, all asserts pass
```

## Files

| File | What it does |
|---|---|
| `common_w.py` | Paths, constants, the pilot's per-cell generator, loaders |
| `build_windows.py` | Stage 1: 20/50/100 ms ILDs from the stored responses, recomputed 5 ms ILD, truncation analysis |
| `analyze_windows.py` | Table checks (differences against RT60, side check, scatter, bins, noise, truncation) → `results/windows_summary.json`, `fig_ild_by_window.png`, `fig_ild_loss_vs_rt60.png` |
| `frontends.py` | Per-window table front ends (stored ITD and window ILD); proposed edge and ratio |
| `run_rules.py`, `analyze_rules.py` | Rules per room and window → `results/rules_summary.json`, `results/rules_tables.md` |
| `run_learning.py`, `analyze_learning.py` | Main, re-evaluation and check runs → `.cache/ild_window/learn/*.json`, `results/learning_summary.json`, `results/learning_tables.md`, `fig_learning_by_room.png` |
| `scaffold/` | Copied unchanged from the pilot (environment, seeding, states, rules, harness); no learning code |
| `throwaway_algorithms/` | Throwaway Q-learning and SARSA, with a README marking it throwaway |
| `check.py` | Re-verifies the windows (independently), ITD unchanged, seeding, and headline numbers (about 40 s) |

Cache (`.cache/ild_window/`, 100 MB): window ILD tables, per-heading parts, per-run learning JSONs, logs.
