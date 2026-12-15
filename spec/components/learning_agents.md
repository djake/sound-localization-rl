# Component: agents

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §3.4 (R2, R5), §4.4 (bins), §4.6, §4.7, §4.9, §4.10, and the component files [interfaces.md](interfaces.md), [grid_and_seeding.md](grid_and_seeding.md), and [environment.md](environment.md).

## What this component is for

An agent receives readings and rewards and chooses actions. This file fixes the one interface every agent implements, so the harness can train and evaluate hand-written rules and learning algorithms the same way. It also specifies the parts that every learning agent shares: the state builders, the schedules, and the saved-policy format.

**Who writes what (D43).** AI agents write everything in this file, the tabular SARSA agent included. The team reviews every pull request; the learner deserves the closest reading, since it carries the results. (This replaces D24, under which the team wrote the learners.)

Anything marked **New** was first written down here and especially needs review. Most details come from the spikes' scaffolding (`spikes/ild_window/scaffold/`), which ran the full pipeline.

## 1. Code layout

| Module | Holds | Written by |
|---|---|---|
| `soundloc/agents/agent.py` | The `Agent` and `AgentSpec` protocols and the contract below | Agents |
| `soundloc/agents/states.py` | The state builder for Option B + ILD | Agents |
| `soundloc/agents/schedules.py` | Linear schedules for the learning rate and ε | Agents |
| `soundloc/agents/baselines.py` | Random agent and the hand-written rules (§4.9) | Agents |
| `soundloc/agents/policy_io.py` | Saving and loading learned policies (R2) | Agents |
| `soundloc/agents/tabular_agent.py` | `TabularAgent`, the base every tabular agent shares (Q table, state builder, schedules, ε-greedy choice, saving policies), and `TabularAgentSettings`, its hyperparameters | Agents |
| `soundloc/agents/sarsa.py` | `SarsaAgent` and `SarsaSpec`. A later tabular agent adds a module like this and writes only its update | Agents |
| `soundloc/agents/network_agent.py` | `NetworkAgent`, the base every network agent shares (inputs, network, optimizer, replay buffer, ε-greedy choice, saving policies), and `NetworkAgentSettings` (§8) | Agents |
| `soundloc/agents/dqn.py`, `soundloc/agents/deep_sarsa.py` | Deep Q-learning and deep Sarsa. Each writes only its learning target (§8) | Agents |

Each kind of agent has a spec: a frozen dataclass of all its hyperparameters with `build(*, seed) -> Agent` (the `AgentSpec` protocol), as `SoundEnvironmentSpec` builds the environment. This replaces `make_agent` and `factory.py` (D61).

## 2. The agent interface (`soundloc/agents/api.py`)

The harness drives one episode like this:

```python
reading = sound_environment.reset(split, episode_idx)
agent.begin_episode(reading, greedy=greedy)
is_terminal = False
while not is_terminal:
    action = agent.act()
    reading, reward, is_terminal = sound_environment.step(action)
    agent.observe(reward, reading, is_terminal)
```

| Method | Contract |
|---|---|
| `begin_episode(reading, *, greedy)` | Called once per episode with the first reading, a pair `(itd_us, ild_db)`. `greedy=False` is a training episode: explore and learn. `greedy=True` is an evaluation episode (below). |
| `act() -> Action` | The action for the current step: 0 turn left, 1 turn right, 2 listen, 3 declare. Called exactly once per step, after `begin_episode` or after an `observe` with `is_terminal=False`. Returns an `Action`, which is a Python `int`. |
| `observe(reward, reading, is_terminal)` | The result of the action just returned. If `is_terminal` is false, `reading` is the new reading. If `is_terminal` is true, `reading` is `None` and the episode is over, either because the agent declared or because it used its last allowed action (a timeout). The agent can tell which from its own last action. |
| `save_policy(path)`, `load_policy(path)` | Learning agents only (§6). |

**Rules.**
1. **Evaluation must not change training (R5).** In a greedy episode the agent does not explore, does not learn, and does not draw from its random generator. How often the harness evaluates can then never change what is learned. (Learning pilot.)
2. **Greedy ties go to the lowest action code**, with no randomness. With an optimistic start, ties are common early on.
3. **Timeouts end the episode for learning purposes.** There is nothing after a terminal step to bootstrap from, whichever way the episode ended (§4.6).
4. **The agent sees only `reading`, `reward`, and `is_terminal`.** It never receives the room, heading, source, or step counter. It may count its own steps.
5. **Randomness comes only from the generator given at construction:** `agent_rng(seed)` from [grid_and_seeding.md](grid_and_seeding.md). The random agent is the one exception to rule 1: it has nothing to learn, so it draws from its generator in every episode.

**The oracle is not an agent.** It needs the hidden source direction, which no agent may see. The harness computes its return from the hidden state (spec §4.6).

## 3. Configuration

The `[agent]` section of the run config ([interfaces.md](interfaces.md) §2), **New**:

```toml
[agent]
kind = "sarsa"            # "sarsa", "random", "no_memory", "check",
                          # "check_2", "both_cues"

[agent.settings]          # tabular agents only (TabularAgentSettings)
alpha_start = 0.01        # E1 varies this: 0.01 or 0.1
epsilon_start = 0.1       # E1 varies this: 0.1 or 0.3
decay_episodes = 200000   # both fall linearly over this many training episodes
alpha_end_factor = 0.1    # alpha ends at alpha_start × this
epsilon_end = 0.01
q_init = 1000.0
itd_bin_edges_us = [40.0, 260.0]            # positive bin edges (§4 below); E6 adds to these two
ild_bin_edges_db = [1.0]
previous_itd_bin_edges_us = [40.0, 260.0]   # for the previous heading
```

The agent's spec builds the agent with `build(seed=...)`. The bin edges (`itd_bin_edges_us`, `ild_bin_edges_db`, `previous_itd_bin_edges_us`) are agent hyperparameters in `TabularAgentSettings`, next to the learning settings, so every agent hyperparameter is listed in one place. The environment doesn't use them (D61).

## 4. State builders (`soundloc/agents/states.py`)

A state builder turns the history of readings and actions into one integer index. The learners use it; the baselines do not. Only Option B + ILD is built (D51); spec §4.7 records the options that were considered.

```python
state_builder = StateBuilder(itd_bin_edges_us=(40.0, 260.0), ild_bin_edges_db=(1.0,), previous_itd_bin_edges_us=(40.0, 260.0))
state = state_builder.reset(reading)           # index for the first step
state = state_builder.update(action, reading)  # index after a non-terminal action
state_builder.n_states                         # size of the table
state_builder.describe(state)                  # readable text, for logs and Q-table inspection
```

**Bins.** Each experiment lists the positive edges, and each edge also applies on the negative side, so k edges make 2k + 1 bins (D63). Bins are numbered from the right, and a value exactly on an edge falls in the bin nearer the center. The previous heading's ITD has its own list. With E1's edges:

| ITD bin | 0 far right | 1 right | 2 center | 3 left | 4 far left |
|---|---|---|---|---|---|
| Range (µs) | o < −260 | −260 ≤ o < −40 | −40 ≤ o ≤ 40 | 40 < o ≤ 260 | o > 260 |

| ILD bin | 0 right | 1 center | 2 left |
|---|---|---|---|
| Range (dB), e = 1 | o < −e | −e ≤ o ≤ e | o > e |

**Option B + ILD.** Kept since the last turn: the sum and count of ITD readings, the sum of ILD readings, and the listen count. Rules (§4.7):

- **Reset:** sums and count start from the first reading (count 1), listens 0, previous bin none, last turn none.
- **Listen:** add the new reading to the sums and count; listens += 1, capped at 3. The means keep using every reading after the cap.
- **Turn:** the previous bin becomes the ITD bin of the mean just before the turn; the last turn becomes the turn's direction; sums and count restart from the reading on arrival (count 1); listens 0.

Index (**New**, matching the spikes so their results stay comparable):

```
itd = ITD bin of (ITD sum / count)          0–4
ild = ILD bin of (ILD sum / count)          0–2
tail = 0                                    if no turn yet
     = 20 · (prev_bin + 1) + 120 · d        otherwise, d = 1 after turn left, 2 after turn right
index = itd + 5 · listens + tail + 360 · ild      0 … 1079
```

With other edges the order is the same and the multipliers follow the number of bins.

With E1's edges: 1,080 entries, 660 reachable. Index 362 is "first reading centered on both cues, nothing else known", where the front/back check can be read off a Q table.

## 5. Schedules and the learner boundary

```python
alpha = LinearSchedule(start=alpha_start, end=alpha_start * alpha_end_factor, steps=decay_episodes)
alpha.value(n_training_episodes_begun)      # start at 0, end from `steps` on, linear between
```

The learner advances its schedules once per **training** episode, in `begin_episode`. Greedy episodes don't advance them.

**What the learner must do.**
- Implement §2's interface with a tabular Q of shape `(n_states, 4)`, float64, every entry starting at `q_init`.
- Choose actions ε-greedily in training, using the agent's generator; greedily in evaluation, ties to the lowest code.
- Use γ = 1, and treat timeouts as terminal.
- SARSA as defined in Sutton & Barto (2nd ed.), §6.4. Its next action is the one its behavior policy actually takes next.
- Pass AT22, AT24, AT25, and AT26.

The update rules follow the textbook; the spec does not restate them.

## 6. Saved policies (`soundloc/agents/policy_io.py`)

A learned policy is saved as `policy.npz` in the run folder (R2), **New**:

| Entry | Content |
|---|---|
| `q` | float64 `(n_states, 4)`, full precision. The pilots rounded Q tables to two decimals, which moved one seed's re-scored return by 8.6 points. |
| `meta_json` | Agent config, state option, bin edges, training episodes completed, schedule values at save time, and package versions |

Loading a policy recreates an agent that acts greedily exactly as the saved one did. Hand-written rules have no policy file; their config is enough.

## 7. Hand-written baselines (`soundloc/agents/baselines.py`)

The definitions are in spec §4.9; four rules are kept (D52). The details below are pinned, because at high noise they move results by 8–16 points (Room recheck). Every rule works on the raw readings with its own small memory, not on a state builder.

- **Centered** means |ITD| ≤ 40 µs (edges included), and for ILD |ILD| ≤ e.
- **No memory:** declare if centered, otherwise turn toward the reading's sign (positive turns left).
- **Check:** as no memory, but before the first turn a centered reading turns toward its sign instead of declaring. Exactly 0 turns left.
- **Check + 2:** whenever a reading at a heading looks centered, gather 2 readings there: the centered one counts, so 1 listen, with no early stop. Then apply check's rule to their mean and start afresh. This repeats at every heading where a reading looks centered.
- **Both cues:** each cue gives a side, +1 left, −1 right, or 0 centered. The side is the ILD side unless ILD is centered, in which case it is the ITD side. A non-zero side turns toward it. Side 0 declares if the agent has already turned. Otherwise it turns toward the sign of ILD, then ITD if ILD is exactly 0, then left.
- **Random:** uniform over the four actions, from the agent's generator.

## 8. Network agents (`soundloc/agents/network_agent.py`)

DQN (Mnih et al., 2015; D66) and deep Sarsa (Sutton & Barto §10.1 with a neural network; D67) give a small network the tabular state's five parts as numbers, so they have no bins and no cap on listens. They implement §2's interface, AT24 and AT25 apply to them, and they differ only in the target.

- **Inputs:** mean ITD / 300 µs, mean ILD / 10 dB, listens / 5, the previous heading's mean ITD / 300 µs, and two 0/1 inputs for the last turn. With `sees_action_count`, also the actions taken this episode / 50. The agent counts its own actions, as rule 4 allows.
- **Network:** two hidden ReLU layers and 4 outputs, trained with Adam on the Huber loss, from a replay buffer and with a target network. It is written in numpy.
- **Target:** r + γ · Q(s', a'), with nothing after a terminal step. The target network scores a'.
  - **DQN:** a' is the best-looking action. With `double_q`, the network being trained picks it; otherwise the target network does.
  - **Deep Sarsa:** a' is the action actually taken next, stored in the replay buffer. Older steps were chosen by earlier versions of the agent, so it is only approximately on-policy.
- **Saved policy:** the network's weights and the settings. It acts as the saved agent did, but can't resume training.

## Acceptance tests

### AT22. State builders match the definitions
- **Covers:** `soundloc/agents/states.py`
- **Pass:**
  1. Scripted sequences give the expected indices, including: a centered first reading on both cues gives 362; a listen after a centered reading moves the index by 5; a fourth listen leaves the listen count at 3 but still updates the means; after turn left from a centered heading, `tail` is 20 · 3 + 120.
  2. Exhaustive enumeration of every reachable state finds exactly 660. No index falls outside 0 … 1079.
  3. Readings exactly on a bin edge fall in the center bin.
  4. `describe` returns distinct text for every reachable index.

### AT34. The bins follow the edges each experiment lists
- **Covers:** `soundloc/agents/states.py`
- **Pass:** each edge adds one bin on each side; with E6's edges, all 1,980 states that can occur have their own index, and each index gives back its state; the previous heading's bin uses its own edges.

### AT23. Baselines behave as specified
- **Covers:** `soundloc/agents/baselines.py`
- **Setup:** the formula front end ([environment.md](environment.md) §3), σ = 0, the 1,600 start cells reached with `_reset_to`.
- **Pass:**
  1. Check, check + 2, and both cues complete 100% of episodes. No memory completes 97.5%: it declares at once when the source starts directly behind (Head+ILD pilot).
  2. Scripted readings reproduce each tie-break in §7: an exactly-zero reading before the first turn turns left; a gather stops after exactly 1 listen; both cues follows ILD when the two cues point opposite ways.
  3. Over 10,000 episodes, the random agent's action shares are each within 1 percentage point of 25%.

### AT24. Agents keep the contract
- **Covers:** every agent, learners included. Run as one shared test that loops over agent kinds.
- **Pass:**
  1. A greedy episode changes neither the agent's Q table nor its random generator's state (except the random agent).
  2. Training 2,000 episodes with an evaluation pass after every 500 gives exactly the same Q table as training 2,000 episodes with no evaluation.
  3. With all Q values equal, the greedy action is 0.
  4. `act` always returns a Python `int` in 0 … 3.

### AT25. Saved policies round-trip exactly
- **Covers:** `soundloc/agents/policy_io.py`
- **Pass:** after saving and loading, `q` is bit-identical, the greedy action matches in every reachable state, and a 1,120-episode greedy evaluation gives the same return to the last digit.

### AT26. A learner learns (smoke test)
- **Covers:** the SARSA agent.
- **Setup:** formula front end, σ_ITD = 20 µs, ρ = 0.025, state B + ILD, the default learning settings above, 400,000 episodes, 4 seeds.
- **Pass:** at least 3 of 4 SARSA seeds end within 3 points of the check rule's return on the same 1,120 validation episodes. On the room tables the pilots' learners ended within about 1 point of the best rule at σ = 20 µs. Each run takes about 25 s.

## Out of scope

- The training loop, evaluation schedule, logging, and checkpoint choice ([harness.md](harness.md)).
- State options other than B + ILD (D51).
- Algorithms other than tabular SARSA (D57), DQN (D66) and deep Sarsa (D67).
