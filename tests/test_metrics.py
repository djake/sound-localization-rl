"""AT29: the metrics, on a small hand-built evaluation file with known answers."""
import json
import math
import statistics

import numpy as np
import pytest

from soundloc.harness.metrics import compute_metrics

# Six episodes, worked by hand. Columns: starting direction, declared, error steps, actions,
# turns, listens, return, oracle return, first ITD reading (µs), turned before declaring, room.
EPISODES = [
    (0,  True,  0,  1,  0,  0,  999,  999, 0,    False, 0),  # ahead, declared at once: completed
    (20, True,  20, 1,  0,  0,  -1,   979, 10,   False, 0),  # behind, declared at once: front/back miss
    (1,  True,  0,  3,  1,  1,  997,  998, 100,  True,  1),  # one left, turned and listened: completed
    (19, False, -1, 50, 25, 25, -50,  980, -20,  False, 1),  # nearly behind, timed out
    (5,  True,  1,  6,  5,  0,  944,  994, 300,  True,  1),  # declared one step off
    (38, True,  0,  3,  2,  0,  997,  997, -150, True,  0),  # two right: completed
]
ROOM_NAMES = ["room_a", "room_b"]


def hand_built_evaluation():
    columns = list(zip(*EPISODES))
    return {
        "start_dir": np.array(columns[0], np.int8),
        "declared": np.array(columns[1], bool),
        "error_steps": np.array(columns[2], np.int8),
        "n_actions": np.array(columns[3], np.int8),
        "n_turns": np.array(columns[4], np.int8),
        "n_listens": np.array(columns[5], np.int8),
        "episode_return": np.array(columns[6], np.float32),
        "oracle_return": np.array(columns[7], np.float32),
        "first_obs_itd_us": np.array(columns[8], np.float32),
        "first_obs_ild_db": np.zeros(6, np.float32),
        "turned_before_declare": np.array(columns[9], bool),
        "room": np.array(columns[10], np.int8),
        "episode_idx": np.arange(6, dtype=np.int32),
        "room_names_json": np.array(json.dumps(ROOM_NAMES)),
    }


@pytest.fixture
def metrics():
    return compute_metrics(hand_built_evaluation())


def test_at29_headline_metrics(metrics):
    assert metrics.n_episodes == 6
    assert metrics.completion == pytest.approx(3 / 6, abs=1e-9)
    # Oracle actions (shortest turn + declare): 1, 21, 2, 20, 6, 3 = 53. The agent took 64.
    assert metrics.actions_relative_to_oracle == pytest.approx(64 / 53, abs=1e-9)


def test_at29_secondary_metrics(metrics):
    returns = [999, -1, 997, -50, 944, 997]
    assert metrics.mean_return == pytest.approx(3886 / 6, abs=1e-9)
    assert metrics.return_standard_error == pytest.approx(statistics.stdev(returns) / math.sqrt(6), abs=1e-9)
    assert metrics.fraction_of_oracle_return == pytest.approx(3886 / 5947, abs=1e-9)
    assert metrics.timeout_rate == pytest.approx(1 / 6, abs=1e-9)
    # Declared episodes: actions 1, 1, 3, 6, 3; errors 0, 20, 0, 1, 0 steps of 9°.
    assert metrics.actions_before_declaring == pytest.approx(14 / 5, abs=1e-9)
    assert metrics.angular_error_deg == pytest.approx(21 * 9 / 5, abs=1e-9)
    assert metrics.listens_per_episode == pytest.approx(26 / 6, abs=1e-9)
    assert metrics.listen_share == pytest.approx(26 / 64, abs=1e-9)


def test_at29_front_back(metrics):
    front_back = metrics.front_back
    # Within 2 steps of ahead: directions 0, 1, 38. Of behind: 20, 19.
    assert front_back.completion_front == pytest.approx(1.0, abs=1e-9)
    assert front_back.completion_back == pytest.approx(0.0, abs=1e-9)
    # Declared near the front: turned in 2 of 3. Near the back, only direction 20 declared, unturned.
    assert front_back.turned_before_declaring_front == pytest.approx(2 / 3, abs=1e-9)
    assert front_back.turned_before_declaring_back == pytest.approx(0.0, abs=1e-9)
    # First ITD centered (|ITD| ≤ 40 µs): directions 0, 20, 19. The two that declared did not turn.
    assert front_back.turned_before_declaring_first_itd_centered == pytest.approx(0.0, abs=1e-9)


def test_at29_by_direction_and_by_room(metrics):
    completion = metrics.by_direction.completion
    assert (completion[0], completion[1], completion[5], completion[19], completion[20], completion[38]) == (1, 1, 0, 0, 0, 1)
    assert math.isnan(completion[10])  # no episodes start there
    assert metrics.by_direction.listens_per_episode[19] == 25
    assert metrics.by_direction.turns_per_episode[38] == 2

    assert metrics.completion_by_room == pytest.approx({"room_a": 2 / 3, "room_b": 1 / 3}, abs=1e-9)
    assert metrics.mean_return_by_room == pytest.approx({"room_a": 1995 / 3, "room_b": 1891 / 3}, abs=1e-9)


def test_metrics_turn_into_plain_data(metrics):
    as_dict = metrics.as_dict()
    assert as_dict["front_back"]["completion_front"] == 1.0
    assert len(as_dict["by_direction"]["completion"]) == 40
    json.dumps(as_dict)
