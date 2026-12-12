Per run: 6,635,984 training steps (400,000 episodes) + 2,838,525 greedy steps (170,720 validation and test episodes).

| Agent | One run, alone (min) | × SARSA | Core-hours, 30 runs | Wall time on 12 workers: 10 runs | 30 runs | 4 settings × 30 runs |
|---|---|---|---|---|---|---|
| SARSA (E1, for reference) | 0.5 | 1× | 0.2 | 0.0 h | 0.0 h | 0.1 h |
| DQN, 2×64 units, update every 1 step | 10.7 | 23× | 5.3 | 0.3 h | 1.0 h | 3.4 h |
| DQN, 2×64 units, update every 4 steps | 3.3 | 7× | 1.7 | 0.1 h | 0.3 h | 1.1 h |
| DQN, 2×128 units, update every 1 step | 17.5 | 38× | 8.8 | 0.6 h | 1.7 h | 5.5 h |
| DQN, 2×128 units, update every 4 steps | 5.1 | 11× | 2.5 | 0.2 h | 0.5 h | 1.6 h |

Slowdown measured with 12 DQN processes at once: 10,636 → 5,627 steps/s each on average (1.89×; slowest process 1.94×). Wall times above use the average.
