# Project Spec: Active Sound Localization with RL

**Team:** Jake Lambert, Rachel Ellinger, Harris Davidson · **Last updated:** 2026-12-05

This is the one document that describes what we are building. It holds only what is true **now**. Where it differs from the proposal (`report/main_proposal.tex`), this document wins. The reasons behind each choice are in [decisions.md](decisions.md), which you don't need to read to follow this document.

## How to read this document

- **Section status.** Each section is marked **Draft** (still changing), **Agreed** (the team has reviewed it), or **Frozen** (ready to build from). Coding agents build only from Frozen sections. Everything is Draft until the team's first review.
- **IDs.** Hypotheses (H1…), experiments (E0…), stretch goals (S1…), code requirements (R1…), acceptance tests (AT1…), open questions (OQ1…), and decisions (D1…) keep their IDs for the life of the project. IDs are never reused.
- **Rooms** have names, not IDs: training rooms T1–T4, held-out rooms HO1–HO4, and the echo-free room. (The spikes called the held-out rooms H1–H3; those names are not hypotheses.)
- **⚠ marks** a value that depends on an open question. The full list of open questions is in [Section 7](#7-open-questions).
- **Source column** in the tables: **P** = proposal · **Dn** = a decision in [decisions.md](decisions.md) · **New** = first written down here, so it especially needs review · spikes, each a throwaway test whose write-up holds the evidence:
  - **Spike** = the [calibration test](../spikes/reverb_itd/RESULTS.md)
  - **HW3** = [findings from Harris's Homework 3](../spikes/hw3_formula/FINDINGS.md), hand-written policies on a formula-only environment
  - **Head spike** = the [first simulated-head test](../spikes/kemar_head/RESULTS.md)
  - **Head follow-up** = the [rotating-head and estimator test](../spikes/kemar_head_followup/RESULTS.md)
  - **Room recheck** = the [homework findings rechecked on a room table](../spikes/room_recheck/RESULTS.md)
  - **Learning pilot** = the [first Q-learning and SARSA pilot](../spikes/learning_pilot/RESULTS.md)
  - **Head+ILD pilot** = the [head, loudness and multi-room pilot](../spikes/head_ild_pilot/RESULTS.md)
  - **ILD window** = the [loudness-window follow-up](../spikes/ild_window/RESULTS.md)
  - **OQ22/HO4 spike** = the [front/back recheck and HO4 build](../spikes/oq22_ho4/RESULTS.md)
- **Build-level detail** (interfaces, file formats, tasks) goes in its own file under [`spec/components/`](components/). This document keeps the summary and links to it. Component files may be drafted before a section is Frozen (D23), but nothing is built from them until it is.

---

## 1. Summary

*Status: Draft*

We are building a simulated head that can turn left and right, and training reinforcement learning agents to find a sound source with it. On each step the agent hears two numbers: the **interaural time difference (ITD)**, the difference in when the sound reaches each ear, and the **interaural level difference (ILD)**, the difference in how loud it is at each ear. A sound dead ahead and its mirror image dead behind give the same readings, so the agent has to turn its head to tell them apart. We want to know whether an RL agent learns to find the source on its own.

We train one algorithm, tabular SARSA, and ask two things: does it find the source, and how do our variables (learning rate, exploration rate, and room) affect how well it does (§2, D57). AI agents write the code, including the learning algorithm, and the team reviews every piece (D43).

**How the system works, in one paragraph:** A room simulator (pyroomacoustics) produces what each ear of a measured dummy head (the MIT KEMAR) records for every combination of head direction and source direction. Two signal-processing steps turn each pair of recordings into readings: GCC-PHAT on the first 5 ms of sound gives the ITD, and the energy ratio over the first 50 ms gives the ILD. We do this once per room and store the results in a table; the spikes have already built all nine (D50). Training draws one of four rooms with different wall materials for each episode. Each step looks up a stored reading, adds a controlled amount of random noise to each number, and gives the pair to the agent. This keeps training fast enough to run many seeds on a laptop.

## 2. Research question

*Status: Draft*

**Research question:** Can a tabular SARSA agent with a simulated head, hearing timing and level differences, learn to find a sound source, and how do our variables affect how well it does? (D57)

- **Does it find the source?** Completion rate and actions relative to the oracle on the test episodes (§4.8), against reference points that give the numbers meaning: random, declaring immediately, the hand-written rules, and the oracle (§4.6, §4.9).
- **Learning rate and exploration rate.** Completion, actions relative to the oracle, and learning curves for each of the four settings of E1 (§3.1).
- **Room.** Completion and actions relative to the oracle in each training room, T1–T4. Descriptive only: there is no formal test of whether echoier rooms are harder.

Noise is held fixed at σ_ITD = 80 µs (§4.4). It is not a variable.

~~H1–H5~~ Retired (D57). The IDs are not reused.

## 3. Experiments and scope

*Status: Draft*

### 3.1 Core experiments

| ID | Experiment | What varies | Answers |
|---|---|---|---|
| **E0** | Pipeline check | Nothing. Figures: the echo-free head table matches the KEMAR data, and each room's readings against the echo-free room. Not to be included in the report. | Trust in the setup |
| **E1** | Main experiment | SARSA at 4 settings: starting learning rate {0.01, 0.1} × starting ε {0.1, 0.3} (§4.10). σ_ITD = 80 µs, trained on T1–T4, scored in each training room, with the baselines scored on the same episodes. | §2, all three parts |
| **E6** | The bins | SARSA at E1's setting α₀ = 0.01, ε₀ = 0.1 with other ITD and ILD bins at the current heading, at three settings (§4.7), 30 runs each. Everything else is E1's, so run i pairs with E1's run i (D63). | Does seeing the cues in finer detail make the agent more accurate, and does it matter where the bins go? |
| **E7** | Longer training | E6's two evenly spaced settings (5 / 3 and 9 / 5 bins) trained for 1,200,000 episodes instead of 400,000, 30 runs each. Everything else is E6's, so run i pairs with E6's run i (D64). | Do more bins pay off with more training? |
| **E8** | An all-or-nothing reward | E6's evenly spaced 5 / 3 bins, with no reward for declaring at a wrong heading (§4.6), 30 runs. Everything else is E6's, so run i pairs with E6's run i (D65). | Does rewarding only the right heading make the agent more accurate, and at what cost in actions? |
| **E10** | Deep Sarsa, first look | Sarsa with a small neural network on continuous readings instead of a table ([learning_agents.md](components/learning_agents.md) §8) and E8's reward, at three settings: random actions falling from 100% to 5%, from 10% to 1% as in E8, and the latter with a learning rate that also falls to a tenth, as in E8, 3 runs each. Scored on validation episodes only (D67). | Does Sarsa's update let a network learn this task? |
| **E11** | Deep Sarsa | The setting chosen in E10, 30 runs, scored on the test episodes. Environment, testbed and run seeds are E8's, so run i pairs with E8's run i (D68). | Does a network on continuous readings beat the table? |
| **Unseen rooms** | Rooms the agents never trained in | The saved agents of E8 and E11, best checkpoint and final policy, on the test episodes in HO1–HO4 (§4.2). Nothing is trained (D69). | Did the agents learn to find sounds, or only these four rooms? |
| **E12** | E1's bins, all-or-nothing reward | Tabular SARSA as in E8, with E1's bins, 30 runs. With E1's α₀ = 0.01, ε₀ = 0.1, E6's evenly spaced 5 / 3 bins and E8, it covers both bins with both rewards, paired run by run (D70). | Do the evenly spaced bins still help once the reward is all-or-nothing? |
| **E13** | Steadier deep Sarsa | E11 with a learning rate that falls to 1/100 instead of 1/10, 10 runs. Scored on validation episodes only (D71). | Does a lower final learning rate stop runs from ending collapsed? |
| ~~E2~~ | ~~Noise sweep~~ | Dropped (D57). The ID is retired. | |
| ~~E3~~ | ~~Room transfer~~ | Dropped (D57). The ID is retired. | |
| ~~E4~~ | ~~Learning-rate and exploration grid~~ | Folded into E1 (D57). The ID is retired. | |

Training draws one of four rooms with different wall materials for each episode (§4.2). There is no separate reverb sweep: the rooms span measured RT60 0.19–0.72 s.

### 3.2 Stretch goals, in priority order

| ID | Stretch goal | Notes |
|---|---|---|
| ~~S1~~ | ~~Moving source~~ | Dropped (D48). The ID is retired. |
| ~~S2~~ | ~~Hardware: a physical two-mic head~~ | Dropped (D27). The ID is retired. |
| **S3** | Monaural agent with a directional microphone | |
| **S4** | Marco Polo (multi-agent) | |

### 3.3 Out of scope

| Item | Why |
|---|---|
| Competing sounds | A whole new dimension (D12). |
| Microphone errors | Not modeled (D12). With ILD in the observation, a gain mismatch between the ears would bias ILD; that is a known limit, not something we test. |
| Level differences by frequency band, and other spectral cues | Bands settle front versus back from one reading about 97% of the time, which would remove the reason to turn (Head spike, D26). The agent gets one overall ILD number. |
| A second axis of rotation (tilt) | Multiplies the table size and the state space. Not on the stretch list. |
| Live room simulation during training | About 1,000× slower per step. Training draws from four precomputed room tables instead (D28). |
| Hardware | Dropped (D27). |
| Sounds other than white noise | The core uses a 50 ms white-noise burst (D40). |
| Algorithms other than tabular SARSA, Q-learning included | D57 (narrows D29). Can be revisited by a new decision: tabular variants need no design change; function-approximation methods need their own features, policy format, and grid. |
| A noise sweep | D57. Noise is fixed at σ_ITD = 80 µs (§4.4, D60). |
| Held-out rooms and a formal test of the room effect | D57. Rooms are training variety; results are reported per training room. The held-out rooms are used only to score E8's and E11's saved agents (D69). |
| A moving source | D48. |
| Building new tables | D50. The nine tables from the spikes are used. |
| Harder acoustic conditions (farther source, other sounds) | D47. The ~5-point room effect at the current settings stands. |

### 3.4 What the experiments require from the code

| ID | Requirement | Needed for |
|---|---|---|
| **R1** | Every run is fully described by a config: rooms (training and evaluation), noise level, agent kind and its settings, seed. These are always config values, never hard-coded, so another algorithm, noise level, or room can be added without changing code (D60). | All |
| **R2** | Every trained policy is saved so it can be evaluated again later. | Re-scoring without retraining |
| **R3** | Each room has a fixed, seeded set of evaluation episodes, so every agent faces the same starts and noise draws. | E1 |
| **R4** | Every evaluation episode is logged with a summary (start, room, actions taken, outcome, return), and a balanced subset of test episodes (1,000 per room) with its full trajectory: actions, readings, and hidden state. Training episodes get a one-row summary (D49). | Example trajectories, debugging |
| **R5** | **Matched environments across agents.** For a given seed, every agent faces the same environment in training and in validation. Details below. | Fair comparison of settings and baselines |

**R5 in detail.** Environment randomness and agent randomness come from separate random streams, so nothing an agent does can change what the environment would have produced.

- **Same episodes.** The environment's randomness for an episode is derived only from (environment seed, training or validation, episode number). Episode k of training therefore starts with the same room, head heading, and source azimuth for every agent on that seed. The same holds for every validation episode.
- **Same readings for the same actions.** Within an episode, the acoustic draw and both noise draws at step t are fixed in advance by (environment seed, episode number, step number). Two agents that take the same actions up to step t receive identical readings. Once their actions differ they are in different geometries, so their readings differ, as they should.
- **Agent randomness is separate.** Exploration, initial values, and any other agent-side randomness use the agent's own stream, set by the same run seed. Changing the agent or its settings never changes the environment's sequence.
- **Validation is identical across agents and across checkpoints.** Every validation pass during training uses the same fixed episode set (R3).

## 4. Problem formulation

*Status: Draft*

Every setting of the problem, with its default value.

### 4.1 Notation

- **Azimuth** is measured in the horizontal plane, **counter-clockwise positive** (positive = to the left). 0 is the room's +x axis.
- **θ** is the source azimuth and **ĥ_t** is the head's heading at step t, both in the room's frame.
- **φ_t = wrap(θ − ĥ_t)** ∈ (−π, π] is the source direction relative to the nose. φ > 0 means the source is to the left.
- **ITD = t_right − t_left**, in µs. A source on the left gives a **positive** ITD. The point-mic reference model is τ(φ) = (b/c)·sin φ.
  The calibration spike script uses the opposite sign. New code follows this document.
- **ILD = 10·log10(E_left / E_right)**, in dB, where E is the energy at each ear over the ILD window. A source on the left gives a **positive** ILD.

### 4.2 World and geometry

| Parameter | Default | Source | Notes |
|---|---|---|---|
| Room model | pyroomacoustics shoebox, 3D, image-source method | D4, Spike | Walls use pyroomacoustics' named materials, whose absorption varies by frequency, or a single absorption value. |
| Training rooms | T1–T4 (table below): one geometry, four wall-material sets, measured RT60 0.19–0.72 s | D28, Head+ILD pilot | |
| Room per training episode | Drawn uniformly from T1–T4, from the environment's random stream | D28 | R5 still holds: the room is part of the episode's draws. |
| Held-out rooms | HO1–HO4 (table below). Never used for training or for any choice. Only E8's and E11's saved agents are scored in them (D69). | D28, D42, D57, D69 | |
| Echo-free room | The training geometry with no reflections | New | The reference for the table checks (AT4–AT6). Not scored in the experiments (D57). |
| Measured RT60 | The mean of the 500 Hz–4 kHz octave-band T30 values, from the simulated responses. Each octave is also recorded. | Head+ILD pilot | Broadband RT60 is dominated by 125 Hz and runs much longer. Image-source rooms measure longer than the Sabine estimate, by 4–6× when absorption is uneven across surfaces. |
| Head position | Off-center, (2.6, 2.2, 1.2) m in the training rooms | D10 | Off-center avoids symmetric reflections. In echoey rooms it also shifts ILD for a source dead ahead by up to 1.4 dB at 50 ms (ILD window). That is part of what makes those rooms harder. |
| Rotation | Left-right only (yaw), about a vertical axis through the head center | P, D9 | |
| Receiver | Simulated head: MIT KEMAR (§4.12) | D25, D50 | Point mics are no longer used for tables. The formula front end for unit tests still uses τ(φ) with b = 0.18 m. |
| Source distance | 1.75 m from head center, at ear height | D10 | Horizontal plane only. Every room must leave a minimum clearance between the source circle and the walls ([acoustic_table.md](components/acoustic_table.md)). |
| Source azimuth grid | 40 values, 9° apart, **on the same grid as the headings** | D14 | |
| Source motion | Static within an episode | P, D48 | A moving source is out of scope. |
| Speed of sound c | 343 m/s | — | |

**Rooms.** Size 6 × 5 × 3 m and head at (2.6, 2.2, 1.2) m unless stated. Wall names are pyroomacoustics material names. West and east walls share a material.

| Room | Use | Floor | Ceiling | West, east | South | North | RT60 (s) | ILD at 90°, 50 ms (dB) |
|---|---|---|---|---|---|---|---|---|
| T1 | Train | perforated_veneered_chipboard | mineral_wool_50mm_40kgm3 | curtains_cotton_0.5 | chairs_upholstered_leather | carpet_hairy | 0.19 | 9.4 |
| T2 | Train | carpet_6mm_closed_cell_foam | acoustical_plaster_25mm | facing_brick | curtains_velvet | curtains_velvet | 0.41 | 8.1 |
| T3 | Train | carpet_6mm_closed_cell_foam | cocos_fibre_roll_29mm | carpet_hairy | smooth_brickwork_10mm_pointing | smooth_brickwork_10mm_pointing | 0.60 | 7.3 |
| T4 | Train | carpet_thin | felt_5mm | smooth_brickwork_10mm_pointing | chairs_unoccupied_plastic | smooth_brickwork_10mm_pointing | 0.72 | 6.9 |
| HO1 | Held out | audience_1_m2 | hanging_absorber_panels_2 | curtains_fabric | curtains_densely_woven | curtains_densely_woven | 0.22 | 10.3 |
| HO2 | Held out | carpet_rubber_5mm | curtains_cotton_0.33 | blinds_open | blinds_open | blinds_open | 0.55 | 8.5 |
| HO3 | Held out: 5.2 × 4.4 × 2.7 m, head at (2.4, 2.1, 1.3) m | audience_floor | curtains_glass_mat | blinds_half_open | curtains_cotton_0.33 | curtains_cotton_0.33 | 0.41 | 8.6 |
| HO4 | Held out | microperforated_glass_sheets | microperforated_glass_sheets | carpet_soft_10mm | carpet_soft_10mm | ceiling_metal_panel | 0.71 | 6.5 |
| Echo-free | Reference | none | | | | | 0 | 11.9 |

Two rooms can share an RT60 and still lose different amounts of ILD (T4 and HO4), so rooms are described by both. The agents train only in T1–T4 (D57); the held-out rooms are used only for the unseen-rooms test (D69). HO4 uses materials not used in any other room; unlike T4, its echoes last longest at high frequencies (0.87 s at 4 kHz). Only about five suitable unused materials remain, so a further held-out room would need a single absorption value (OQ22/HO4 spike). HO3's nearest source position is 0.35 m from a wall, which meets the 0.3 m minimum clearance the builder enforces ([acoustic_table.md](components/acoustic_table.md)).

### 4.3 Source signal

| Parameter | Default | Source | Notes |
|---|---|---|---|
| Signal | White-noise burst, 50 ms | D10, D40 | Other sounds are out of the core (§3.3). |
| Sample rate fs | 48 kHz | D10 | |
| Mic self-noise (SNR) | None by default | D6 | Noise enters through the internal-noise terms in §4.4. SNR stays available as a setting. At low SNR the onset detector (§4.4) would need a threshold tied to the noise floor; untested. |

### 4.4 Observation

The agent receives two numbers per reading, ITD and ILD (D26). Each reading is built in two stages:

```
k = floor(u_t · K)                                         (one stored burst, shared by both cues)
(r_ITD, r_ILD) = table[room][heading][source][k]           (acoustic reading)
o_t = (r_ITD + σ_ITD · z_t,  r_ILD + σ_ILD · z'_t)         (internal noise, two independent streams)
σ_ILD = ρ · σ_ITD                                          (one noise dial)
```

| Parameter | Default | Source | Notes |
|---|---|---|---|
| Acoustic pipeline | One pipeline: pyroomacoustics recordings at each ear → onset detection → ITD and ILD | D4, D25 | |
| Tables | The nine tables the spikes built with this pipeline, committed in the project's file format in `spikes/shared_tables/tables/` ([acoustic_table.md](components/acoustic_table.md)) | D50, D55 | No table builder is written. New rooms would need one. |
| Table shape | 40 headings × 40 source azimuths per room, indexed `[heading_idx][source_idx]`, each reading a pair (ITD, ILD) | D7, D14 | One table per combination of room, sound, and receiver. |
| Readings per cell K | 200, each from a different random noise burst | D7 | |
| Onset | The first sample where the combined short-time level of both ears (RMS over the last 0.5 ms, root-sum-square of the two ears) reaches 10% of its maximum, then step back 0.5 ms | Head follow-up | Found from the signal itself, not from the known emission time. |
| ITD estimator | 5 ms Hann window from the onset. GCC-PHAT with the PHAT-weighted cross-spectrum kept only from 200 Hz to 8 kHz. Lag search ±1 ms. 16× upsampling (1.3 µs steps), with no parabola fit: the tables' `meta_json` says "a parabola fit", but the code that built them has none. The **largest positive** peak. | Head follow-up, D32 | Passes AT6 in every cell for the head and for point mics. The full 100 ms window fails with a head in reverb. |
| ILD estimator | 10·log10(E_left / E_right) over a 50 ms rectangular window from the same onset, all frequencies | ILD window, D32 | 50 ms is the shortest window at which the rooms clearly differ, and it equals the burst length. At 5 ms every room looks identical to the echo-free room. At 100 ms the side check weakens and Q-learning is less stable. |
| Built-in ILD scatter | About 0.2 dB echo-free and 0.3–0.4 dB in the rooms, between bursts | ILD window | Present even at σ = 0, so σ = 0 is not noise-free for ILD. ITD's scatter is about 1–2 µs. |
| σ_ITD, pilots' base condition | 20 µs | D6, D38 | Small next to the 86 µs ITD change from one turn away from center. Used in the pilots and in some tests; not in the experiments. |
| σ_ITD in the experiments | **Fixed at 80 µs**, so σ_ILD = 2.0 dB. No sweep. | D57, D60 | Noise is not a variable (§2). At 20 µs the rooms scored within about 1 point of each other; at 80 µs they separate in RT60 order (about 5 points echo-free to T4) and listening pays off (ILD window spike). |
| ρ, ILD noise per µs of ITD noise | 0.025 dB/µs, so σ_ILD = 0.5 dB at base and 2.0 dB at σ_ITD = 80 µs | D32, ILD window | Derived by the rule below. |
| What the agent sees | Only o_t. Never the room, θ, ĥ_t, or φ_t. | P | Hidden state is logged for analysis (R4) but never passed to agents. |

**Why add noise at all?** Simulated readings are nearly perfect, so without added noise the "listen" action is useless. We frame the Gaussian terms as neural/internal noise, a standard modeling device in hearing science (D6).

**Discretization (tabular agents).** Five ITD bins and three ILD bins.

| ITD bin | Range (µs) | Meaning at σ = 0, with the head |
|---|---|---|
| far right | o < −260 | φ from −36° to −144° |
| right | −260 ≤ o < −40 | |
| center | −40 ≤ o ≤ 40 | Only dead ahead and dead behind |
| left | 40 < o ≤ 260 | |
| far left | o > 260 | φ from 36° to 144° |

| ILD bin | Range (dB) |
|---|---|
| right | o < −1.0 |
| center | −1.0 ≤ o ≤ 1.0 |
| left | o > 1.0 |

**How the ILD edge and noise are derived (D32).** Both come from one measured number: the ILD change when the source moves one turn (9°) off center, averaged over the training rooms (2.08 dB at 50 ms).
1. **Edge** e = half that change, rounded to 0.25 dB: 1.0 dB. This mirrors the ITD edge, ±40 µs, about half of ITD's 86 µs one-turn change.
2. **Noise ratio** ρ = e / 40 µs: 0.025 dB/µs. ILD's edge then sits at the same multiple of its noise as ITD's edge does, at every noise level. Rounding only e, then deriving ρ from it, keeps that ratio fixed (New).

The values are computed once from the training-room tables, recorded in the run config, and frozen before the final runs. If the training rooms or the ILD window change, they are recomputed. Held-out rooms never feed into them. AT20 checks the computation.

### 4.5 Actions and dynamics

| Parameter | Default | Source | Notes |
|---|---|---|---|
| Action set | {turn left, turn right, listen, declare} | P | |
| Turn size | 9°, so 40 headings | P | |
| Reading after an action | **Every action except declare returns one reading**, taken after any motion has finished | D15 | "Listen" means stay put and draw a fresh reading. |
| Declare | The answer is the current heading. The episode ends. | P | |
| Start state | Room, heading, and source azimuth drawn independently and uniformly (training). Evaluation starts are balanced (§4.8). | P, D28 | |
| Initial observation | One reading at the starting heading, given before the first action | New | |

### 4.6 Reward and termination

| Parameter | Default | Source | Notes |
|---|---|---|---|
| Step cost | −1 per action, including declare | P | |
| Declaration reward | 1000 · (1 − Δθ/π), where Δθ ∈ [0, π] is the angle between the source and the declared heading, measured the short way round | D19, D33 | Declaring one turn (9°) off costs 50 points, the same as 50 actions. |
| Declaration reward, E8 only | 1000 if Δθ = 0, otherwise 0 | D65 | No credit for being close. The oracle's return is unchanged; declaring immediately averages 24. |
| Step limit | 50 actions; then the episode ends with no declaration reward. A declare as the 50th action earns its declaration reward. | D37 | |
| Timeout, for learners | Treated as the end of the episode, with no bootstrapping | D37 | The state does not include the step count. |
| Discount γ | 1 | P | Episodes are finite, and the step cost already penalizes delay. |

**Reference returns** (σ = 0):
- **Oracle** (knows θ, turns the short way, declares): return = 1000 − (d + 1), where d is the number of turns. Averaged over random starts, the **oracle averages 989.**
- **Declaring immediately** averages **499, which is 50% of the oracle.** Values near this mean nothing has been learned.
- **Running out the step limit** returns −50.

**Reference action counts** (σ = 0), for the headline metric (§4.8):
- **Oracle:** d + 1 actions from a start d turns away. Averaged over random starts, **11 actions.**
- **Declaring immediately:** 1 action, but completes only the 1 start in 40 that already faces the source (2.5%).

**The reward is a training signal, not a result** (D58). Its scale was chosen so that listening can pay off (below). Results are reported as completion and actions relative to the oracle, which don't depend on that choice.

**Why 1000 and not 100?** Under the proposal's 100, one action cost as much as 1.8° of error, so a listen could never pay for itself. On the head with ITD and ILD, one more reading gains about 6 points at σ = 40 µs and 14 points at σ = 80 µs under 1000, and loses at every noise level under 100 (Head+ILD pilot). Under 1000, listening can be worth it.

### 4.7 Agent state

The environment emits raw readings o_t. **Each agent builds its own state** from the history of readings and actions. This keeps the environment the same for every agent.

**Core state: Option B plus ILD** (D34). The agent's state has five parts:

| Part | Values |
|---|---|
| ITD bin of the mean ITD at the current heading | 5 |
| Listens at the current heading, capped at 3 | 4 (0–3) |
| ITD bin of the final mean at the previous heading, or none | 6 |
| Last turn direction, or none | 3 |
| ILD bin of the mean ILD at the current heading | 3 |

That is 1,080 table entries, of which 660 can occur (the previous bin is none exactly when the last turn is none). Definitions:
- **"At the current heading"** means since the last turn. The reading heard on arriving counts toward both means, but it is not a listen.
- The means keep using every reading after the listen count reaches its cap of 3.
- **"Previous heading"** is the final ITD mean just before the last turn.
- **First step:** the means are the initial reading, listens 0, previous none, last turn none.

**Other bins, E6 only** (D63). E6 has the same five parts, with other bins at the current heading: one setting adds edges to E1's, one spaces that many bins evenly, and one spaces as many bins as E1 evenly. The previous heading keeps E1's bins.

| | ITD edges, current heading (µs) | ILD edges (dB) | ITD / ILD bins | States that can occur |
|---|---|---|---|---|
| E1 | ±40, ±260 | ±1 | 5 / 3 | 660 |
| E6, E1's edges and more | ±40, ±100, ±180, ±260 | ±1, ±3 | 9 / 5 | 1,980 |
| E6, evenly spaced | ±20, ±60, ±100, ±140 | ±0.7, ±2.1 | 9 / 5 | 1,980 |
| E6, evenly spaced | ±40, ±120 | ±1 | 5 / 3 | 660 |

**Options considered, not built (D51).**

| Option | Definition | Size | Status |
|---|---|---|---|
| A. Proposal | (ITD bin of o_t, ITD bin of o_{t−1} or none, previous action or none) | 120 entries, 80 can occur (declare is never a previous action) | Learned to match the check rule fastest but did not learn to listen more under noise (Learning pilot). |
| B. Evidence summary | Option B above without the ILD part | 360 entries, 220 can occur | The only ITD-only memory that learned to listen more as noise rose (Learning pilot). No experiment needs an ITD-only agent. |
| Minimal | Current ITD bin plus a "have I turned?" bit | 10 | Unreliable in the Learning pilot. |

### 4.8 Evaluation

| Parameter | Default | Source | Notes |
|---|---|---|---|
| Training rooms | T1–T4, one drawn per episode | D28 | |
| Final evaluation ("test") | 20,000 episodes per room: 500 from each of the 40 starting directions (the source direction relative to the nose at the start), starting heading drawn at random. Greedy policy, fixed seeds. **Every room is scored on the same episodes**, so differences between rooms are paired. | D20, D37, D53 | R3. Rooms: T1–T4 (D57). With 30 seeds, the spread between seeds outweighs the episode count. |
| Validation during training | 1,120 episodes per pass on the training rooms, one room per block of 40 episodes, 7 blocks per room, so starts stay balanced within each room. Before training, then every 5,000 training episodes. | D37, D53, Head+ILD pilot | 1,120 is a multiple of 160, so blocks split evenly across 4 rooms (New). |
| Checkpoint choice | Chosen on validation, reported on test | D37 | Validation is shared by every run, so a score chosen on it is optimistic. |
| Hand-written rules | Scored on the same test episodes as the agents | D35 | The success bar compares like with like. |
| Completion | The agent declares while facing the source exactly (Δθ = 0) | D59 | The source is always on a heading, so this is always possible. Timeouts and any miss, one step included, count as failures. The timeout rate is reported separately. |
| Primary metrics | **Completion rate** · **actions relative to the oracle**: the agent's mean actions per episode ÷ the oracle's mean actions (d + 1) on the same episodes, with a timeout counted as its 50 actions, reported as a multiple (e.g. 2.3×) · learning curves of both against training episodes (greedy validation, median and spread across runs) | P, D8, D58 | Two numbers, because speed alone rewards declaring at once and completion alone ignores wasted actions. Return is used for choosing checkpoints and settings (§4.10, [harness.md](components/harness.md)), not as a result. |
| Secondary metrics | Return and fraction of oracle return · angular error at declaration · steps before declaring · fraction of steps spent listening · completion and listens by starting direction and by room | P, D20, HW3 | The by-direction breakdown shows front–back failures. |
| Success | A learning curve that levels off. There is no fixed completion bar: the pilots' 99% was for a one-step tolerance at σ 20 µs, and is not expected with exact completion at σ 80 µs (D60). Completion and actions relative to the oracle are **compared** with the best hand-written rule (§4.9) as paired differences per run on the same test episodes, median and 95% interval, with no pass/fail margin. | P, D35, D45, D58 | |
| Room comparison | Return and completion in each of T1–T4, median and spread across runs. Paired, since every room is scored on the same episodes. Descriptive: no pass/fail test. | D57 | Replaces the room-effect test (D31). |

### 4.9 Baselines

| Baseline | Definition | Source |
|---|---|---|
| Random | Uniform over the 4 actions | P |
| No memory | Turn toward the side the ITD reading points to. Declare when it is centered (\|o_ITD\| ≤ 40 µs, edges included). | HW3, D35 |
| Check | As no memory, but it never declares before it has turned at least once. A centered reading before the first turn turns toward its sign (exactly 0 turns left). | HW3, D35 |
| Check + 2 readings | As check, but whenever a reading looks centered it gathers 2 readings at that heading (the centered one counts, so 1 listen) and decides on their mean, then starts afresh. | HW3, D35, D52 |
| Both cues | Each cue gives a side: left, right, or centered (ITD edge ±40 µs, ILD edge from §4.4). The ILD side wins unless ILD is centered, then the ITD side decides. Not centered: turn toward that side. Both centered: declare if it has already turned, otherwise turn toward the sign of ILD (then ITD, then left). | Head+ILD pilot, D35, D52 |
| Oracle | Knows θ. An upper bound only, not a target. | P |

**Agents are compared with the best rule at σ_ITD = 80 µs:** the rule with the highest completion, ties broken by fewer actions. In the pilots, check + 2 had the best return at σ = 80 µs; which rule completes most under the exact rule is measured, not assumed. Check + 4 and the gathering versions of both cues were dropped (D52): none was ever the best rule, and both cues + 2 collapsed at σ = 80 µs. It requires ILD to read centered before declaring, so it is sensitive to the edge-to-noise ratio, which the rule in §4.4 holds fixed.

The proposal's strategy, one extra turn every episode, is replaced by check (D35). Turning toward the reading already brings a source behind the head round to the front (HW3).

### 4.10 Training budget

| Parameter | Default | Source | Notes |
|---|---|---|---|
| Training episodes per run | 400,000 | D37, Head+ILD pilot | Curves level off by then. 1,000,000 episodes changed results by less than 1 point. |
| Learning rate and exploration | Starting values: each of E1's four settings. Both fall linearly over the first 200,000 episodes: the learning rate to a tenth of its start, exploration to 0.01. ε-greedy. | D30 | |
| E1 settings | Starting learning rate {0.01, 0.1} × starting ε {0.1, 0.3}, at σ_ITD = 80 µs, trained on T1–T4. | D57 | 4 settings × 30 runs = 120 runs. |
| Initial values | Q = 1000 for every entry (optimistic) | Learning pilot | |
| Runs | 30 independent runs per setting. Run i is seeded with i, so it can be reproduced. | D37 | |
| Cost | About 25 s per 400,000-episode run on this laptop | Head+ILD pilot | Experiments use up to 8 workers (D54). The tables already exist (D50). |
| Failed runs | Reported, not dropped | D37 | One Q-learning run in the Head+ILD pilot collapsed into timeouts (return 832): a greedy policy looping on "listen". |

### 4.11 Acoustic front end

- **Swappable acoustic front end.** The environment asks a front end for a reading at the current geometry. The table front end draws from a table. A formula front end, used only for fast unit tests, returns τ(φ) for ITD and a synthetic ILD (D39). Episode logic, agents, and the harness don't know which one is in use.
- Hardware is dropped (D27), so the settings no longer need to match a physical rig.

### 4.12 Receiver: the simulated head

The receiver is a table-builder setting. The environment, agents, reward, and harness don't change with it.

| Parameter | Value | Source | Notes |
|---|---|---|---|
| Head model | MIT KEMAR, normal pinna (Gardner & Martin, 1994) | Head spike | Free to use if cited. Loaded with pyroomacoustics' `MeasuredDirectivityFile`. Each ear's measured response is rotated with the heading. |
| Direction lookup | Nearest measured direction (`interp_order=None`) | Head spike | The interpolated mode corrupts ITD. KEMAR is measured every 5°, so the lookup is at most 2.5° off our 9° grid. |
| ITD range | Up to about 770 µs, near 108° (just behind the ear) | Head follow-up | Point mics peak at 525 µs at 90°. The curve is bumpier than a sine. The reference for tests is KEMAR's own echo-free table read with the same estimator. |
| ILD range | Up to about 18 dB, with a dip to about 12 dB at 90° | Head+ILD pilot | It gives the side, not the angle. One turn from dead ahead gives 3.55 dB at 5 ms; one turn from dead behind only 1.45 dB. |
| Front/back from one reading | With the 50 ms ILD window, one continuous ITD + ILD reading tells front from back 78% of the time at base noise in the training mix (79–87% per room; 92% at σ = 0, which is not in the sweep). Binned, as a tabular agent sees it, 53%, where 50% is chance. Dead ahead against dead behind stays at 50%. Near the sides, ITD alone separates mirror pairs (up to 227 µs apart), but they fall in the same bin. | Head follow-up, OQ22/HO4 spike, D41 | Measured with a nearest-mean classifier per mirror pair (φ against 180° − φ), features scaled by their within-class spread, readings pooled over all headings, averaged over all 19 pairs. These choices matter: they moved the answer between 54% and 95% in the pilots. |
| Table build time | Already built (D50). For a new room: about 17–21 core-minutes per material room (the upper end with 110 ms of stored responses); 5–6 for a single absorption value; about 3 for echo-free | Head+ILD pilot, OQ22/HO4 spike | Named materials make pyroomacoustics simulate each octave band. Uses the 100 ms shortcut (only echoes arriving within 100 ms are simulated), which relies on a pyroomacoustics internal: pin pyroomacoustics 0.10.1. |
| Extra dependencies | `python-sofa`, `netCDF4` (with `cftime`, `certifi`), and the KEMAR SOFA file | Head follow-up | The standard download path works. It fetches all of pyroomacoustics' SOFA files (125 MB) unless `PYROOMACOUSTICS_DATA_PATH` is set. |

## 5. Conventions

*Status: Draft*

Rules that apply to every component (D16).

- **Grid indices in code.** Head headings and source azimuths are stored as **integer grid indices 0–39** (9° per step), not as float angles. Convert to radians only where the physics needs it (table builder, reward calculation). Convert to degrees only for logs, plots, and the report.
- **Units in names.** Variable and config names carry their units, e.g. `turn_size_deg`, `azimuth_rad`, `itd_us`, `ild_db`, `sigma_us`, `heading_idx`.
- **Descriptive names** (D56, New). Names say what the thing is: `readings_by_source`, not `rd`; `room_table`, not `tbl`. No abbreviations beyond the unit suffixes above and the cue names ITD and ILD. Exceptions: short loop indices (`i`, `k`) and symbols that match a formula in this document (`q`, `alpha`, `epsilon`, `gamma`).
- **Config files use degrees or grid indices.** Angles in a config are in degrees (or indices) and are converted once, at load time.
- **ITD is passed between components in µs and ILD in dB.** A reading is the pair `(itd_us, ild_db)`, in that order, everywhere: table entries, observations, and logs.

## 6. Acceptance tests

*Status: Draft*

Each test is implemented as an automated test and must pass before the component it covers counts as done. In tests that compare cells, the 80 cells whose source is dead ahead or dead behind have no "wrong side" and are excluded from sign checks.

### AT1. Retired
Retired with the point-mic table builder (D50). The ID is not reused.

### AT2. Grid-index conversions round-trip and wrap correctly
- **Covers:** shared angle/grid utilities used by all components (§5)
- **Pass:**
  1. For all 40 indices, index → radians → degrees → index returns the original index.
  2. The wrapped angular difference is correct across the 0°/360° boundary, e.g. heading_idx 39 vs. 0 is 9°, not 351°. Check every pair of indices against the shortest-way-round distance, min(|i − j|, 40 − |i − j|) × 9°.

### AT3. Agents on the same seed face the same environment
- **Covers:** environment and harness seeding (R3, R5)
- **Pass:**
  1. Two different agents trained with the same seed log identical rooms, starting headings, and source azimuths for every training episode and every validation episode.
  2. Replaying one fixed action sequence in the same episode (same seed, same episode number) twice returns identical readings at every step.
  3. Changing only the agent, or only the agent's settings (e.g. exploration rate), leaves items 1 and 2 unchanged.
  4. Changing the seed changes the episode starts.

### AT4. An echo-free table depends only on the relative direction
- **Covers:** the echo-free table: whether the head was turned correctly when it was built (§4.2, §4.12).
- **Setup:** room with no reflections, no mic noise, no internal noise.
- **Pass:** any two cells with the same (source_idx − heading_idx) mod 40 have **median** readings within 5 µs (ITD) and 0.7 dB (ILD) of each other. Medians, because each cell has its own random bursts and the estimator has rare outliers. This catches a head rotated the wrong way or about the wrong point.

### AT5. The echo-free head table matches the KEMAR data
- **Covers:** the head receiver (§4.12)
- **Setup:** head receiver, room with no reflections, no mic noise, no internal noise.
- **Pass:** for every cell, the median reading is within **1 sample (≈ 20.8 µs)** for ITD and **0.5 dB** for ILD of the values computed with the same estimators (GCC-PHAT ITD, 50 ms ILD) from the raw KEMAR responses at the nearest measured direction, with a source on the left giving positive values. The pilots agreed to within 1.3 µs and 0.38 dB (with the 5 ms ILD); `tests/test_table_kemar.py` on the committed table, 2.6 µs and 0.16 dB.

### AT6. Each room's table is sound
- **Covers:** the estimators' settings in reverb (§4.4). Run for every room's table, held-out rooms included, since all nine are committed.
- **Setup:** the room's table and the echo-free table built with the same receiver and estimator, no internal noise.
- **Pass:**
  1. **ITD:** in at least 95% of cells the median reading is within 1 sample (≈ 20.8 µs) of the same cell's echo-free median, and no cell's median falls on the wrong side of zero by more than 1 sample. For point mics, at least 99% of cells within 5 µs.
  2. **ILD:** at least 99% of cell medians are on the correct side of zero, and every failure is within one turn of directly behind. ILD is not compared with the echo-free value, because the rooms are meant to differ at 50 ms.

### AT20. The ILD edge and noise ratio follow the rule
- **Covers:** the derivation in §4.4
- **Pass:** computed from the four training-room tables, the mean one-turn ILD change, the edge e, and the ratio ρ match the values in the run config, and e / ρ = 40 µs exactly. Swapping a held-out table in for a training table changes nothing unless it is listed as a training room.

### Tests defined in component files

These keep their AT numbers but are written out in the component file they belong to. All are drafts (D23). AT1, AT10, AT11, AT12, and AT21 were retired with the table builder (D50).

| ID | Test | File |
|---|---|---|
| AT7 | Left, right, and turning follow the sign convention | [grid_and_seeding.md](components/grid_and_seeding.md) |
| AT8 | Episode draws are fixed in advance | [grid_and_seeding.md](components/grid_and_seeding.md) |
| AT9 | Evaluation starts are balanced | [grid_and_seeding.md](components/grid_and_seeding.md) |
| AT13 | The table files follow the contract | [acoustic_table.md](components/acoustic_table.md) |
| AT14 | Configs are validated | [interfaces.md](components/interfaces.md) |
| AT15 | Rewards and endings match §4.6 | [environment.md](components/environment.md) |
| AT16 | Readings follow actions | [environment.md](components/environment.md) |
| AT17 | Internal noise is added as specified | [environment.md](components/environment.md) |
| AT18 | Misuse fails loudly | [environment.md](components/environment.md) |
| AT19 | Rooms are drawn and balanced as specified | [grid_and_seeding.md](components/grid_and_seeding.md) |
| AT22 | State builders match the definitions | [learning_agents.md](components/learning_agents.md) |
| AT23 | Baselines behave as specified | [learning_agents.md](components/learning_agents.md) |
| AT24 | Agents keep the contract | [learning_agents.md](components/learning_agents.md) |
| AT25 | Saved policies round-trip exactly | [learning_agents.md](components/learning_agents.md) |
| AT26 | A learner learns (smoke test) | [learning_agents.md](components/learning_agents.md) |
| AT27 | Runs are repeatable | [harness.md](components/harness.md) |
| AT28 | Evaluation logs are complete and consistent | [harness.md](components/harness.md) |
| AT29 | Metrics are computed correctly | [harness.md](components/harness.md) |
| AT30 | Choices never read test results | [harness.md](components/harness.md) |
| ~~AT31~~ | Retired with the room-effect test (D57) | |
| AT32 | Every figure and table builds | [analysis.md](components/analysis.md) |
| AT33 | The numbers match the harness | [analysis.md](components/analysis.md) |
| AT34 | The bins follow the edges each experiment lists | [learning_agents.md](components/learning_agents.md) |

## 7. Open questions

When a question is resolved: update the affected section above, add a line to [decisions.md](decisions.md), and move the question to the Resolved list at the bottom.

None are open as of 2026-12-05. The last five were settled by D44–D48.

### Resolved

| ID | Question | Outcome |
|---|---|---|
| OQ2 | What does the agent's state contain? | D34: Option B plus an ILD bin (§4.7) |
| OQ3 | Which algorithms, and how many? | D29: tabular Q-learning and SARSA; narrowed to SARSA by D57 |
| OQ4 | Which noise levels? | D38: base 20 µs, ILD noise on the same dial; the sweep was dropped by D57, and the experiments use 80 µs (D60) |
| OQ5 | Which held-out rooms? | D28: HO1–HO4; not used, by D57 |
| OQ7 | Are the bin edges right? | D32: ITD edges kept; ILD edge and noise derived by rule (§4.4) |
| OQ8 | Training budget, seeds, step limit | D37: 400,000 episodes, 30 runs, 50 actions (§4.10) |
| OQ9 | Which proposal experiments get cut? | D12: see §3.3 |
| OQ11 | Hardware | D27: dropped |
| OQ13 | Should the core include a reverb sweep? | D28: replaced by four training rooms with different wall materials |
| OQ14 | What sound should the source play? | D40: 50 ms white noise for the core |
| OQ15 | Is the source on the heading grid or anywhere on the circle? | D14: on the grid |
| OQ16 | Does a turn also return a reading? | D15: yes |
| OQ18 | Is the front–back check too rare to study as planned? | D36: H2 reframed; H2 retired by D57 |
| OQ19 | Do we adopt the homework's baselines and balanced evaluation? | D35: yes, plus a both-cues rule (§4.8, §4.9) |
| OQ20 | Can the formula-only environment be used for tests and pilots? | D39: unit tests only, with a synthetic ILD |
| OQ21 | Do we use a simulated head, and how? | D25, D26: the head replaces the point mics, and the agent also hears ILD |
| OQ22 | Does one reading still leave front/back unresolved with the 50 ms ILD window? | D41: yes. 78% continuous, 53% binned, dead ahead against dead behind 50% |
| OQ1 | How central should the algorithm comparison be? | D44, then D57: SARSA only, so there is no algorithm comparison |
| OQ6 | Are harder acoustic conditions needed? | D47: no |
| OQ10 | Moving source design | D48: no moving source; S1 retired |
| OQ12 | What to do with the old `sim/` code? | D46: deleted |
| OQ17 | What margin counts as matching the best rule, and which metric leads? | D45: a paired comparison with its interval, not a pass/fail margin. D58: completion and actions relative to the oracle lead, not return |
