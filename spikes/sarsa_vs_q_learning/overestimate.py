"""Start-state value estimate (max Q) minus the greedy return the best policy actually earns, on the
1,120 validation episodes, per run. Run from the repo root."""
import numpy as np
from pathlib import Path
from soundloc.environment import Split
from soundloc.experiments.e1 import E1, SOUND_ENVIRONMENT, TESTBED
from soundloc.experiments.e5 import E5
from soundloc.harness.episode import run_episode
env = SOUND_ENVIRONMENT.build(0)   # validation episodes come from eval_seed, the same for every run
for e1, e5 in zip(E1, E5):
    out = {}
    for exp in (e1, e5):
        gaps, gaps_declare = [], []
        for r in range(exp.n_runs):
            agent = exp.agent.build(seed=r)
            agent.load_policy(Path("runs") / exp.name / f"run_{r:02d}" / "policy_best.npz")
            est, ret = [], []
            for i in range(TESTBED.validation_episodes):
                reading = env.reset(Split.VALIDATION, i)
                est.append(agent.q[agent.state_builder.reset(reading)].max())
                ret.append(run_episode(agent, env, Split.VALIDATION, i, greedy=True, room=None, record_trajectory=False).episode_return)
            gaps.append(np.mean(est) - np.mean(ret))
        out[type(exp.agent).__name__] = np.array(gaps)
    s, q = out["SarsaSpec"], out["QLearningSpec"]
    print(f"{e1.name.removeprefix('E1_'):22s} start-state estimate minus actual greedy return: "
          f"SARSA median {np.median(s):+.1f} [{s.min():+.1f}, {s.max():+.1f}]   Q-learning median {np.median(q):+.1f} [{q.min():+.1f}, {q.max():+.1f}]   Q higher in {int(np.sum(q > s))}/30")
