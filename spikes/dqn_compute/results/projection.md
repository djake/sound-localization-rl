Per run: 6,635,984 training steps (400,000 episodes) + 2,838,525 greedy steps (170,720 validation and test episodes).

| Agent | One run, alone (min) | × SARSA | Core-hours, 30 runs | Wall time on 8 workers: 10 runs | 30 runs | 4 settings × 30 runs |
|---|---|---|---|---|---|---|
| SARSA (E1, for reference) | 1.0 | 1× | 0.5 | 0.1 h | 0.1 h | 0.5 h |
| DQN, 2×64 units, update every 1 step | 18.6 | 18× | 9.3 | 1.2 h | 2.5 h | 9.3 h |
| DQN, 2×64 units, update every 4 steps | 6.0 | 6× | 3.0 | 0.4 h | 0.8 h | 3.0 h |
| DQN, 2×128 units, update every 1 step | 35.4 | 35× | 17.7 | 2.4 h | 4.7 h | 17.7 h |
| DQN, 2×128 units, update every 4 steps | 9.6 | 9× | 4.8 | 0.6 h | 1.3 h | 4.8 h |

Slowdown measured with 5 DQN processes at once: 6,116 → 3,902 steps/s each (1.57×). Wall times above assume 2× on 8 workers, as E1 saw.
