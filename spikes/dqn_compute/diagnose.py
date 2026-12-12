"""Why the untuned DQN never declares: a look inside one trained network.

    uv run python spikes/dqn_compute/diagnose.py [--version h64_every4] [--run 0]

Retrains one learning-test run exactly (same version, same seed, so the same network as
results/learning/<version>/run_NN.json) and then, at the first state of each of E1's 1,120
validation episodes, reads the network's Q value for every action. Compares them with what the
greedy policy actually earns, and with what declaring would earn. Writes
results/learning/diagnosis_<version>_run_NN.json. Diagnosis only: it changes no setting.

All values are on the network's scale: rewards divided by 1000, so one action costs 0.001 and
declaring facing the source earns 0.999.
"""
import os

for _var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from dqn import DqnSpec  # noqa: E402
from learning_test import OUT, TRAINING_EPISODES, VERSIONS  # noqa: E402
from speed_test import dqn_settings  # noqa: E402

from soundloc import grid  # noqa: E402
from soundloc.environment import Action, Split  # noqa: E402
from soundloc.experiments.e1 import SOUND_ENVIRONMENT, TESTBED  # noqa: E402
from soundloc.harness.episode import run_episode  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", default="h64_every4", choices=list(VERSIONS))
    parser.add_argument("--run", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES)
    args = parser.parse_args()

    hidden, update_every = VERSIONS[args.version]
    environment = SOUND_ENVIRONMENT.build(args.run)
    agent = DqnSpec(dqn_settings(hidden, update_every)).build(seed=args.run)
    for episode_idx in range(args.episodes):
        run_episode(agent, environment, Split.TRAIN, episode_idx, greedy=False, room=None, record_trajectory=False)

    scale = agent.settings.reward_scale
    q_first, facing, greedy_returns = [], [], []
    for episode_idx in range(TESTBED.validation_episodes):
        reading = environment.reset(Split.VALIDATION, episode_idx)
        start = environment.hidden_state()
        q_first.append(agent.q_values(agent.features.reset(reading)))
        facing.append(grid.error_steps(start.heading_idx, start.source_idx) == 0)
        greedy_returns.append(run_episode(agent, environment, Split.VALIDATION, episode_idx, greedy=True, room=None,
                                          record_trajectory=False).episode_return / scale)
    q = np.array(q_first)
    facing = np.array(facing)
    greedy_returns = np.array(greedy_returns)
    best = q.argmax(axis=1)
    listen, declare = q[:, Action.LISTEN], q[:, Action.DECLARE]

    def share(mask: np.ndarray) -> dict:
        return {Action(a).name: float(np.mean(best[mask] == a)) for a in range(len(Action))}

    result = {
        "version": args.version, "run": args.run, "training_episodes": args.episodes,
        "first_state_greedy_action_share": share(np.ones(len(best), bool)),
        "mean_q_first_state": {Action(a).name: float(q[:, a].mean()) for a in range(len(Action))},
        "mean_greedy_return": float(greedy_returns.mean()),
        "facing_source_at_start": {
            "episodes": int(facing.sum()),
            "greedy_action_share": share(facing),
            "mean_q_declare": float(declare[facing].mean()),
            "mean_q_listen": float(listen[facing].mean()),
            "true_value_declare_now": (SOUND_ENVIRONMENT.settings.declare_scale - SOUND_ENVIRONMENT.settings.step_cost) / scale,
            "mean_q_listen_minus_declare": float((listen - declare)[facing].mean()),
            "share_listen_above_declare": float(np.mean(listen[facing] > declare[facing])),
        },
        "one_action_cost": SOUND_ENVIRONMENT.settings.step_cost / scale,
    }
    path = OUT / f"diagnosis_{args.version}_run_{args.run:02d}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
