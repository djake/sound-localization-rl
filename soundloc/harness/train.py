"""One run of an experiment (spec harness.md §2).

1. Write the run's config and the tables it uses.
2. Train, validating before the first training episode and then every `validate_every` episodes.
   Each time validation gives the best mean return so far, save the policy as policy_best.npz.
3. Save the final policy as policy_final.npz.
4. Load the best policy and score it on every test room.
5. Write summary.json: the metrics for every validation pass, for each test room, and for every
   test room together. Its presence marks the run as complete.

Test results never inform a choice: the best checkpoint is chosen on validation alone.
"""
import json
import time
from pathlib import Path

import numpy as np

from soundloc.agents.agent import AgentWithPolicy
from soundloc.environment import Split
from soundloc.harness.episode import EpisodeLog, run_episode, write_episode_logs
from soundloc.harness.experiment import Experiment
from soundloc.harness.metrics import compute_metrics, load_evaluation, pool_evaluations
from soundloc.table import load_named_table

# Where experiments write their runs: runs/ at the top of the repository (git-ignored).
RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


def run_dir(experiment: Experiment, run_idx: int, *, runs_dir: Path) -> Path:
    return runs_dir / experiment.name / f"run_{run_idx:02d}"


def do_run(experiment: Experiment, run_idx: int, *, runs_dir: Path) -> Path:
    """Do one run in runs_dir (usually RUNS_DIR) and return its folder."""
    started = time.perf_counter()
    folder = run_dir(experiment, run_idx, runs_dir=runs_dir)
    # Each run is seeded with its index, which makes it reproducible. The seed fixes the training
    # episodes and the agent's own random choices; nothing else differs between runs.
    seed = run_idx
    (folder / "eval").mkdir(parents=True, exist_ok=True)

    spec = experiment.sound_environment
    testbed = experiment.testbed
    # Every file numbers rooms by their place in this list.
    room_names = list(dict.fromkeys(spec.training_rooms + spec.test_rooms))
    _write_json(folder / "config.json", experiment.run_config(run_idx=run_idx, seed=seed))
    _write_json(folder / "tables.json", [
        {"table_id": room, "sha256": load_named_table(room).sha256} for room in room_names
    ])

    sound_environment = spec.build(seed)
    agent = experiment.agent.build(seed=seed)
    step_limit = sound_environment.settings.step_limit

    # The headline numbers from each validation pass, for summary.json and the learning curves.
    validation: dict[int, dict[str, float]] = {}

    def validate(n_trained: int) -> float:
        logs = [
            run_episode(
                agent, sound_environment, Split.VALIDATION, episode_idx, greedy=True, room=None, record_trajectory=False,
            )
            for episode_idx in range(testbed.validation_episodes)
        ]
        path = folder / "eval" / f"val__{n_trained}.npz"
        write_episode_logs(path, logs, room_names=room_names, step_limit=step_limit)
        metrics = compute_metrics(load_evaluation(path))
        validation[n_trained] = {
            "completion": metrics.completion,
            "actions_relative_to_oracle": metrics.actions_relative_to_oracle,
            "mean_return": metrics.mean_return,
        }
        return metrics.mean_return

    # Validation and checkpoints. Ties go to the earlier checkpoint, hence ">" not ">=".
    validation_returns = {0: validate(0)}
    best_checkpoint = 0
    if isinstance(agent, AgentWithPolicy):
        agent.save_policy(folder / "policy_best.npz")

    training = _TrainingSummary(testbed.training_episodes)
    n_steps = 0
    for episode_idx in range(testbed.training_episodes):
        log = run_episode(
            agent, sound_environment, Split.TRAIN, episode_idx, greedy=False, room=None, record_trajectory=False,
        )
        training.record(episode_idx, log, room_names)
        n_steps += log.n_actions

        n_trained = episode_idx + 1
        if n_trained % testbed.validate_every == 0 or n_trained == testbed.training_episodes:
            validation_returns[n_trained] = validate(n_trained)
            if validation_returns[n_trained] > validation_returns[best_checkpoint]:
                best_checkpoint = n_trained
                if isinstance(agent, AgentWithPolicy):
                    agent.save_policy(folder / "policy_best.npz")

    training.write(folder / "train_summary.npz")
    if isinstance(agent, AgentWithPolicy):
        agent.save_policy(folder / "policy_final.npz")

    test: dict[str, dict] = {}
    test_all_rooms: dict = {}
    if testbed.run_test:
        if isinstance(agent, AgentWithPolicy):
            agent.load_policy(folder / "policy_best.npz")
        for room in spec.test_rooms:
            logs = [
                run_episode(
                    agent, sound_environment, Split.TEST, episode_idx, greedy=True, room=room,
                    record_trajectory=episode_idx < testbed.test_episodes_logged_step_by_step,
                )
                for episode_idx in range(testbed.test_episodes_per_room)
            ]
            write_episode_logs(folder / "eval" / f"test__{room}.npz", logs, room_names=room_names, step_limit=step_limit)
        test, test_all_rooms = test_metrics(folder, spec.test_rooms)

    wall_time_s = time.perf_counter() - started
    _write_json(folder / "summary.json", {
        "best_checkpoint": best_checkpoint,
        "validation": {str(n_trained): values for n_trained, values in validation.items()},
        "test": test,
        "test_all_rooms": test_all_rooms,
        "wall_time_s": wall_time_s,
        "training_steps_per_second": n_steps / wall_time_s,
    })
    return folder


def test_metrics(folder: Path, test_rooms: tuple[str, ...]) -> tuple[dict[str, dict], dict]:
    """The metrics from a run's test files: for each room, and for every room together (each
    test episode counted once)."""
    evaluations = {room: load_evaluation(folder / "eval" / f"test__{room}.npz") for room in test_rooms}
    by_room = {room: compute_metrics(evaluation).as_dict() for room, evaluation in evaluations.items()}
    return by_room, compute_metrics(pool_evaluations(list(evaluations.values()))).as_dict()


class _TrainingSummary:
    """One row per training episode, kept in arrays rather than as 400,000 logs."""

    def __init__(self, n_episodes: int) -> None:
        self.room = np.zeros(n_episodes, np.int8)
        self.n_actions = np.zeros(n_episodes, np.int8)
        self.declared = np.zeros(n_episodes, bool)
        self.error_steps = np.zeros(n_episodes, np.int8)
        self.episode_return = np.zeros(n_episodes, np.float32)

    def record(self, episode_idx: int, log: EpisodeLog, room_names: list[str]) -> None:
        self.room[episode_idx] = room_names.index(log.room)
        self.n_actions[episode_idx] = log.n_actions
        self.declared[episode_idx] = log.declared
        self.error_steps[episode_idx] = log.error_steps
        self.episode_return[episode_idx] = log.episode_return

    def write(self, path: Path) -> None:
        np.savez(
            path, room=self.room, n_actions=self.n_actions, declared=self.declared,
            error_steps=self.error_steps, episode_return=self.episode_return,
        )


def _write_json(path: Path, content: object) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n")
