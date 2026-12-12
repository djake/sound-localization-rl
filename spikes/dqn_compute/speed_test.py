"""Speed test: how many steps per second a DQN trains and plays at, next to SARSA on the same
machine, and what that means for one run at E1's budget.

    uv run python spikes/dqn_compute/speed_test.py [--workers N] [--out results/<machine>]

The defaults (5 workers, results/) reproduce the first laptop run.

Every number comes from the real environment (E1's rooms and noise) driven by the real
run_episode, as the harness does. BLAS is held to one thread, as each E2 run would be one process
on one core.

Parts:
1. SARSA calibration: one full E1 training run (400,000 episodes, seed 0), timed, plus one
   validation pass. Gives the steps in an E1-sized run and SARSA's speed on this machine today.
2. DQN, one process at a time: 2 network sizes × 2 update rates. After the replay buffer fills to
   learn_start, train for ~60,000 steps, timed; then one validation pass (1,120 greedy episodes).
3. DQN, --workers processes at once, to see how much a busy machine slows each process.

Writes <out>/speed.json.
"""
import os

for _var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from dqn import DqnSettings, DqnSpec  # noqa: E402

from soundloc.environment import Split  # noqa: E402
from soundloc.experiments.e1 import E1, SOUND_ENVIRONMENT, TESTBED  # noqa: E402
from soundloc.harness.episode import run_episode  # noqa: E402

TIMED_TRAINING_STEPS = 60_000
DEFAULT_PARALLEL_WORKERS = 5


def dqn_settings(hidden: int, update_every: int, gamma: float = 1.0) -> DqnSettings:
    return DqnSettings(
        hidden=hidden, learning_rate=5e-4, batch_size=64, buffer_size=100_000, learn_start=1_000,
        update_every=update_every, target_sync_steps=2_000, epsilon_start=1.0, epsilon_end=0.05,
        decay_episodes=200_000, gamma=gamma,
    )


def time_validation(agent, environment) -> dict:
    started = time.perf_counter()
    steps = 0
    for episode_idx in range(TESTBED.validation_episodes):
        steps += run_episode(agent, environment, Split.VALIDATION, episode_idx, greedy=True, room=None, record_trajectory=False).n_actions
    seconds = time.perf_counter() - started
    return {"episodes": TESTBED.validation_episodes, "steps": steps, "seconds": seconds, "steps_per_second": steps / seconds}


def sarsa_calibration() -> dict:
    experiment = E1[0]  # α0 0.01, ε0 0.1, the featured setting
    environment = SOUND_ENVIRONMENT.build(0)
    agent = experiment.agent.build(seed=0)
    started = time.perf_counter()
    steps = 0
    for episode_idx in range(TESTBED.training_episodes):
        steps += run_episode(agent, environment, Split.TRAIN, episode_idx, greedy=False, room=None, record_trajectory=False).n_actions
    seconds = time.perf_counter() - started
    return {
        "setting": experiment.name,
        "training": {"episodes": TESTBED.training_episodes, "steps": steps, "seconds": seconds, "steps_per_second": steps / seconds,
                     "mean_actions_per_episode": steps / TESTBED.training_episodes},
        "validation_after_training": time_validation(agent, environment),
    }


def dqn_timing(hidden: int, update_every: int, with_validation: bool = True) -> dict:
    environment = SOUND_ENVIRONMENT.build(0)
    agent = DqnSpec(dqn_settings(hidden, update_every)).build(seed=0)
    episode_idx = 0
    # Fill the buffer to learn_start without timing it: before that there are no updates.
    while agent.buffer.size < agent.settings.learn_start:
        run_episode(agent, environment, Split.TRAIN, episode_idx, greedy=False, room=None, record_trajectory=False)
        episode_idx += 1
    first_episode, steps_before, updates_before = episode_idx, agent.n_training_steps, agent.n_updates
    started = time.perf_counter()
    while agent.n_training_steps - steps_before < TIMED_TRAINING_STEPS:
        run_episode(agent, environment, Split.TRAIN, episode_idx, greedy=False, room=None, record_trajectory=False)
        episode_idx += 1
    seconds = time.perf_counter() - started
    steps = agent.n_training_steps - steps_before
    result = {
        "hidden": hidden, "update_every": update_every, "batch_size": agent.settings.batch_size,
        "training": {"episodes": episode_idx - first_episode, "steps": steps, "updates": agent.n_updates - updates_before,
                     "seconds": seconds, "steps_per_second": steps / seconds},
    }
    if with_validation:
        result["validation"] = time_validation(agent, environment)
    return result


def _parallel_worker(_: int) -> float:
    return dqn_timing(64, 1, with_validation=False)["training"]["steps_per_second"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=DEFAULT_PARALLEL_WORKERS, help="DQN processes at once in part 3")
    parser.add_argument("--out", type=Path, default=HERE / "results", help="folder for speed.json")
    args = parser.parse_args()
    workers = args.workers

    results: dict = {"timed_training_steps": TIMED_TRAINING_STEPS}

    print("1. SARSA calibration (one full E1 training run)...", flush=True)
    results["sarsa"] = sarsa_calibration()
    print(json.dumps(results["sarsa"], indent=1), flush=True)

    print("2. DQN, one process at a time...", flush=True)
    results["dqn_solo"] = []
    for hidden in (64, 128):
        for update_every in (1, 4):
            r = dqn_timing(hidden, update_every)
            results["dqn_solo"].append(r)
            print(f"   hidden {hidden}, update every {update_every}: train {r['training']['steps_per_second']:,.0f} steps/s, "
                  f"greedy {r['validation']['steps_per_second']:,.0f} steps/s", flush=True)

    print(f"3. DQN, {workers} processes at once (hidden 64, update every step)...", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        per_process = list(pool.map(_parallel_worker, range(workers)))
    results["dqn_parallel"] = {"workers": workers, "hidden": 64, "update_every": 1, "steps_per_second_each": per_process}
    print(f"   per process: {', '.join(f'{x:,.0f}' for x in per_process)} steps/s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "speed.json").write_text(json.dumps(results, indent=1))
    print(f"Wrote {args.out / 'speed.json'}")


if __name__ == "__main__":
    main()
