"""Learning test: does the throwaway DQN learn our task, how many training episodes does it need to
level off, and how close does it get to SARSA? (HANDOFF.md, step 2.)

    uv run python spikes/dqn_compute/learning_test.py [--runs N] [--workers N]

The handoff's four versions (2×64 or 2×128 units, one update every step or every 4 steps, γ = 1),
otherwise the settings in speed_test.dqn_settings, which are untuned. Two follow-up versions, run
only when named with --versions, are the cheapest one with γ = 0.99 and with γ = 0.8. Each run trains for E1's
400,000 episodes in E1's environment and is validated before training and then every 10,000
episodes on E1's 1,120 validation episodes. The metrics come from the project's own harness code
(write_episode_logs + compute_metrics), so they mean exactly what they mean for SARSA.

Run r of every version is seeded with r, as E1's harness seeds its runs. One process per run, all
at once, BLAS held to one thread.

Each run writes results/learning/<version>/run_NN.json after every validation pass, so a crash
keeps a partial curve. A run whose file says it finished is skipped when the script is started
again; an unfinished one starts over.
"""
import os

for _var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from dqn import DqnSpec  # noqa: E402
from speed_test import dqn_settings  # noqa: E402

from soundloc.environment import Split  # noqa: E402
from soundloc.experiments.e1 import SOUND_ENVIRONMENT, TESTBED  # noqa: E402
from soundloc.harness.episode import run_episode, write_episode_logs  # noqa: E402
from soundloc.harness.metrics import compute_metrics, load_evaluation  # noqa: E402

# Version name → (units in each hidden layer, one update every this many training steps, γ).
# The first four are the handoff's. None of them learned (RESULTS.md, part 2). The last two are
# the follow-ups the team approved: the cheapest version with the standard γ = 0.99, then with
# γ = 0.8, the value Ledder et al. (arXiv:2409.10048) used for DQN head orientation.
VERSIONS = {
    "h64_every4": (64, 4, 1.0),
    "h64_every1": (64, 1, 1.0),
    "h128_every4": (128, 4, 1.0),
    "h128_every1": (128, 1, 1.0),
    "h64_every4_gamma0.99": (64, 4, 0.99),
    "h64_every4_gamma0.8": (64, 4, 0.8),
}
HANDOFF_VERSIONS = ["h64_every4", "h64_every1", "h128_every4", "h128_every1"]
TRAINING_EPISODES = TESTBED.training_episodes   # 400,000, E1's budget
VALIDATE_EVERY = 10_000
OUT = HERE / "results" / "learning"


def default_runs() -> int:
    return 4 if (os.cpu_count() or 1) >= 16 else 3


def do_run(version: str, run_idx: int, training_episodes: int, validate_every: int, out: Path) -> dict:
    settings = dqn_settings(*VERSIONS[version])
    seed = run_idx
    path = out / version / f"run_{run_idx:02d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    environment = SOUND_ENVIRONMENT.build(seed)
    agent = DqnSpec(settings).build(seed=seed)
    room_names = list(dict.fromkeys(SOUND_ENVIRONMENT.training_rooms + SOUND_ENVIRONMENT.test_rooms))
    step_limit = environment.settings.step_limit

    record: dict = {
        "version": version, "run": run_idx, "seed": seed, "settings": asdict(settings),
        "training_episodes": training_episodes, "validate_every": validate_every,
        "validation_episodes": TESTBED.validation_episodes, "finished": False, "curve": [],
    }
    started = time.perf_counter()
    validation_seconds = 0.0

    with tempfile.TemporaryDirectory() as scratch:
        def validate(n_trained: int) -> None:
            nonlocal validation_seconds
            t0 = time.perf_counter()
            logs = [
                run_episode(agent, environment, Split.VALIDATION, episode_idx, greedy=True, room=None, record_trajectory=False)
                for episode_idx in range(TESTBED.validation_episodes)
            ]
            eval_path = Path(scratch) / "val.npz"
            write_episode_logs(eval_path, logs, room_names=room_names, step_limit=step_limit)
            metrics = compute_metrics(load_evaluation(eval_path))
            validation_seconds += time.perf_counter() - t0
            record["curve"].append({
                "episodes": n_trained,
                "completion": metrics.completion,
                "actions_relative_to_oracle": metrics.actions_relative_to_oracle,
                "mean_return": metrics.mean_return,
                "timeout_rate": metrics.timeout_rate,
                "greedy_steps": int(sum(log.n_actions for log in logs)),
                "training_steps": agent.n_training_steps,
                "updates": agent.n_updates,
                "epsilon": agent.epsilon,
                "elapsed_s": time.perf_counter() - started,
            })
            _write_json(path, record)

        validate(0)
        for episode_idx in range(training_episodes):
            run_episode(agent, environment, Split.TRAIN, episode_idx, greedy=False, room=None, record_trajectory=False)
            n_trained = episode_idx + 1
            if n_trained % validate_every == 0 or n_trained == training_episodes:
                validate(n_trained)

    wall = time.perf_counter() - started
    record.update({
        "finished": True,
        "wall_time_s": wall,
        "validation_time_s": validation_seconds,
        "training_steps": agent.n_training_steps,
        "updates": agent.n_updates,
        "training_steps_per_second": agent.n_training_steps / (wall - validation_seconds),
    })
    _write_json(path, record)
    return record


def _write_json(path: Path, content: object) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(content, indent=1) + "\n")
    tmp.replace(path)


def _finished(path: Path) -> bool:
    try:
        return bool(json.loads(path.read_text()).get("finished"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=default_runs(), help="runs per version (default 3, or 4 on 16+ cores)")
    parser.add_argument("--workers", type=int, default=None, help="processes at once (default: one per run)")
    parser.add_argument("--versions", nargs="+", default=HANDOFF_VERSIONS, choices=list(VERSIONS))
    parser.add_argument("--episodes", type=int, default=TRAINING_EPISODES, help="training episodes per run (for smoke tests)")
    parser.add_argument("--validate-every", type=int, default=VALIDATE_EVERY)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    jobs = [
        (version, run_idx) for run_idx in range(args.runs) for version in args.versions
        if not _finished(args.out / version / f"run_{run_idx:02d}.json")
    ]
    workers = args.workers or len(jobs)
    print(f"{len(jobs)} runs to do, {workers} at once", flush=True)
    if not jobs:
        return
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(do_run, v, r, args.episodes, args.validate_every, args.out): (v, r) for v, r in jobs}
        for future in as_completed(futures):
            version, run_idx = futures[future]
            r = future.result()
            last = r["curve"][-1]
            print(f"{version} run {run_idx:02d}: done in {r['wall_time_s'] / 60:.1f} min, "
                  f"completion {last['completion']:.3f}, actions/oracle {last['actions_relative_to_oracle']:.2f}", flush=True)


if __name__ == "__main__":
    main()
