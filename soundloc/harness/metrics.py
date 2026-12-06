"""The numbers that describe how an agent did, computed from one evaluation file (spec harness.md
§4).

The two headline numbers (D58):
- completion: the share of episodes declared while facing the source exactly;
- actions relative to the oracle: the agent's mean actions per episode divided by the oracle's
  (turn straight to the source, then declare), on the same episodes. A timeout counts as all its
  actions.

Return is used to choose checkpoints and settings, and is reported only as a secondary number.
"""
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from soundloc.grid import N_DIRECTIONS
from soundloc.harness.episode import EPISODE_ARRAYS

# Degrees between neighbouring directions.
STEP_DEG = 360 / N_DIRECTIONS
# "Within 18°" of straight ahead or directly behind: within 2 grid steps (spec harness.md §4).
NEAR_STEPS = 2
# A first reading counts as centered within ±40 µs, the spec's ITD center edge (§4.4). This is
# part of the measure's definition, so it stays fixed whatever edges an agent uses.
CENTERED_ITD_US = 40.0

type Evaluation = Mapping[str, np.ndarray]


@dataclass(frozen=True)
class ByDirection:
    """One value per starting direction (the source relative to the nose: 0 ahead, 20 behind)."""
    completion: tuple[float, ...]
    listens_per_episode: tuple[float, ...]
    turns_per_episode: tuple[float, ...]


@dataclass(frozen=True)
class FrontBack:
    """How the agent handles sources near straight ahead and near directly behind, where ITD alone
    can't tell front from back. Turning before declaring is how an agent checks (D60)."""
    completion_front: float
    completion_back: float
    # Of the episodes declared, the share that turned at least once first.
    turned_before_declaring_front: float
    turned_before_declaring_back: float
    # The same share, for episodes whose first ITD reading was centered.
    turned_before_declaring_first_itd_centered: float


@dataclass(frozen=True)
class Metrics:
    n_episodes: int
    completion: float
    actions_relative_to_oracle: float
    mean_return: float
    return_standard_error: float
    fraction_of_oracle_return: float
    # The oracle's mean return on the same episodes.
    oracle_mean_return: float
    timeout_rate: float
    # Over declared episodes only.
    actions_before_declaring: float
    angular_error_deg: float
    listens_per_episode: float
    # Listens as a share of all actions.
    listen_share: float
    front_back: FrontBack
    by_direction: ByDirection
    # Room name → value.
    completion_by_room: dict[str, float]
    mean_return_by_room: dict[str, float]

    def as_dict(self) -> dict:
        return asdict(self)


def load_evaluation(path: Path) -> Evaluation:
    with np.load(path, allow_pickle=False) as contents:
        return {name: contents[name] for name in contents.files}


def pool_evaluations(evaluations: list[Evaluation]) -> Evaluation:
    """Several evaluation files as one, for metrics over all of them: for example, one run's test
    files for every room. Only the per-episode arrays are kept. The files must number rooms the
    same way."""
    room_names_json = {str(evaluation["room_names_json"]) for evaluation in evaluations}
    if len(room_names_json) != 1:
        raise ValueError(f"the files number rooms differently: {sorted(room_names_json)}")
    pooled = {name: np.concatenate([evaluation[name] for evaluation in evaluations]) for name in EPISODE_ARRAYS}
    pooled["room_names_json"] = np.array(room_names_json.pop())
    return pooled


def compute_metrics(evaluation: Evaluation) -> Metrics:
    """All the metrics for one evaluation file."""
    declared = evaluation["declared"]
    error_steps = evaluation["error_steps"].astype(int)
    n_actions = evaluation["n_actions"].astype(int)
    n_listens = evaluation["n_listens"].astype(int)
    n_turns = evaluation["n_turns"].astype(int)
    episode_return = evaluation["episode_return"].astype(float)
    oracle_return = evaluation["oracle_return"].astype(float)
    start_dir = evaluation["start_dir"].astype(int)
    turned_before_declare = evaluation["turned_before_declare"]
    room = evaluation["room"].astype(int)
    room_names = json.loads(str(evaluation["room_names_json"]))

    completed = declared & (error_steps == 0)
    # The oracle turns the short way to the source, then declares.
    oracle_actions = np.minimum(start_dir, N_DIRECTIONS - start_dir) + 1

    def share(condition: np.ndarray, among: np.ndarray) -> float:
        return float(np.mean(condition[among])) if np.any(among) else float("nan")

    near_front = _within_steps_of(start_dir, 0)
    near_back = _within_steps_of(start_dir, N_DIRECTIONS // 2)
    first_itd_centered = np.abs(evaluation["first_obs_itd_us"]) <= CENTERED_ITD_US
    front_back = FrontBack(
        completion_front=share(completed, near_front),
        completion_back=share(completed, near_back),
        turned_before_declaring_front=share(turned_before_declare, near_front & declared),
        turned_before_declaring_back=share(turned_before_declare, near_back & declared),
        turned_before_declaring_first_itd_centered=share(turned_before_declare, first_itd_centered & declared),
    )

    directions = range(N_DIRECTIONS)
    by_direction = ByDirection(
        completion=tuple(share(completed, start_dir == d) for d in directions),
        listens_per_episode=tuple(_mean_where(n_listens, start_dir == d) for d in directions),
        turns_per_episode=tuple(_mean_where(n_turns, start_dir == d) for d in directions),
    )

    rooms_present = sorted(set(room.tolist()))
    n_episodes = len(episode_return)
    return Metrics(
        n_episodes=n_episodes,
        completion=float(np.mean(completed)),
        actions_relative_to_oracle=float(np.mean(n_actions) / np.mean(oracle_actions)),
        mean_return=float(np.mean(episode_return)),
        return_standard_error=float(np.std(episode_return, ddof=1) / np.sqrt(n_episodes)) if n_episodes > 1 else float("nan"),
        fraction_of_oracle_return=float(np.mean(episode_return) / np.mean(oracle_return)),
        oracle_mean_return=float(np.mean(oracle_return)),
        timeout_rate=float(np.mean(~declared)),
        actions_before_declaring=_mean_where(n_actions, declared),
        angular_error_deg=_mean_where(error_steps * STEP_DEG, declared),
        listens_per_episode=float(np.mean(n_listens)),
        listen_share=float(np.sum(n_listens) / np.sum(n_actions)),
        front_back=front_back,
        by_direction=by_direction,
        completion_by_room={room_names[r]: share(completed, room == r) for r in rooms_present},
        mean_return_by_room={room_names[r]: _mean_where(episode_return, room == r) for r in rooms_present},
    )


def _within_steps_of(start_dir: np.ndarray, centre: int) -> np.ndarray:
    distance = np.abs(start_dir - centre) % N_DIRECTIONS
    return np.minimum(distance, N_DIRECTIONS - distance) <= NEAR_STEPS


def _mean_where(values: np.ndarray, where: np.ndarray) -> float:
    return float(np.mean(values[where])) if np.any(where) else float("nan")
