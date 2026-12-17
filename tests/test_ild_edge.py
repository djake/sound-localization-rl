"""AT20: the ILD edge and the ILD noise ratio follow the rule in spec §4.4.

Both come from one measured number: how much the ILD changes when the source moves one turn off
center, averaged over the training rooms. The edge is half of that, rounded to 0.25 dB, and the
noise ratio is the edge divided by the ITD center edge, so the two cues' edges sit at the same
multiple of their noise (D32). This checks that E1's values are the ones the rule gives, and that
only the training rooms feed into them.

The one-turn ILD is measured as in spikes/ild_window/analyze_windows.py, which first derived the
values: the median of each cell's K readings, rearranged by the source's direction relative to the
nose, then the median over headings; one turn is half the difference between one turn left and
one turn right of the nose.
"""
import numpy as np
import pytest

from soundloc.environment import RoomName
from soundloc.experiments.e1 import E1, SOUND_ENVIRONMENT
from soundloc.grid import N_DIRECTIONS
from soundloc.table import load_named_table

# The ILD change over the training rooms that spec §4.4 records, in dB.
SPEC_MEAN_ONE_TURN_ILD_DB = 2.08
# The edge is rounded to this step, in dB (spec §4.4).
EDGE_STEP_DB = 0.25


def one_turn_ild_db(table_id: RoomName) -> float:
    """The ILD change when the source is one turn off center in this room, in dB."""
    cell_medians = np.median(load_named_table(table_id).ild_db.astype(np.float64), axis=2)
    headings = np.arange(N_DIRECTIONS)[:, None]
    relative = np.arange(N_DIRECTIONS)[None, :]
    # [heading_idx][relative_idx]: the source's direction counted from the nose.
    by_relative = cell_medians[headings, (headings + relative) % N_DIRECTIONS]
    ild_by_relative = np.median(by_relative, axis=0)
    one_left, one_right = ild_by_relative[1], ild_by_relative[N_DIRECTIONS - 1]
    return float(0.5 * (one_left - one_right))


def mean_one_turn_ild_db(training_rooms: tuple[RoomName, ...]) -> float:
    return float(np.mean([one_turn_ild_db(room) for room in training_rooms]))


def derive_ild_edge_db(training_rooms: tuple[RoomName, ...]) -> float:
    """Half the training rooms' mean one-turn ILD, rounded to 0.25 dB."""
    half = mean_one_turn_ild_db(training_rooms) / 2
    return round(half / EDGE_STEP_DB) * EDGE_STEP_DB


def test_at20_mean_one_turn_ild_matches_spec():
    mean = mean_one_turn_ild_db(SOUND_ENVIRONMENT.training_rooms)
    assert round(mean, 2) == SPEC_MEAN_ONE_TURN_ILD_DB


@pytest.mark.parametrize("experiment", E1, ids=lambda experiment: experiment.name)
def test_at20_ild_edge_and_noise_ratio_follow_the_rule(experiment):
    agent_settings = experiment.agent.settings
    environment_settings = experiment.sound_environment.settings
    edge = derive_ild_edge_db(experiment.sound_environment.training_rooms)

    assert agent_settings.ild_bin_edges_db == (edge,)
    # The ratio comes from the rounded edge, so the two edges stay in exactly the same proportion
    # to their noise.
    assert environment_settings.ild_noise_ratio_db_per_us == pytest.approx(
        edge / agent_settings.itd_bin_edges_us[0], abs=1e-12)
    assert agent_settings.ild_bin_edges_db[0] / environment_settings.ild_noise_ratio_db_per_us == 40.0
    assert agent_settings.itd_bin_edges_us[0] == 40.0


def test_at20_only_the_listed_training_rooms_count():
    training_rooms = SOUND_ENVIRONMENT.training_rooms
    edge = derive_ild_edge_db(training_rooms)

    # Listing the same rooms in another order changes nothing.
    assert derive_ild_edge_db(tuple(reversed(training_rooms))) == edge

    # A held-out room has a different one-turn ILD, so it would move the edge if it were used:
    # swapping ho1 in for t4 gives 1.25 dB, not 1.0. The edge therefore depends on which rooms are
    # listed for training, and the rooms the agents are tested in never feed into it unless they
    # are training rooms too.
    swapped = (*training_rooms[:-1], "ho1__white50__kemar")
    assert derive_ild_edge_db(swapped) != edge
