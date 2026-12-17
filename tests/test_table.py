"""AT13, AT4, AT6, and AT16 item 5: the committed room tables, and reading from them.

AT5 (the echo-free table matches the raw KEMAR data) is in test_table_kemar.py, as a slow test.
"""
import json
from dataclasses import replace

import numpy as np
import pytest

from soundloc import grid
from soundloc.environment import Action, Split
from soundloc.seeding import episode_draws
from soundloc.experiments.e1 import SOUND_ENVIRONMENT
from soundloc.sound_environment import SoundEnvironment
from soundloc.table import TABLES_DIR, RoomTable, load_named_table, load_table

ROOMS = ("t1", "t2", "t3", "t4", "ho1", "ho2", "ho3", "ho4")
ALL_TABLES = [f"{room}__white50__kemar" for room in ROOMS] + ["echofree__white50__kemar"]
ECHO_FREE = "echofree__white50__kemar"
# One sample at 48 kHz, in microseconds.
ONE_SAMPLE_US = 1e6 / 48_000


def relative_idx_grid():
    """relative_idx for every [heading_idx][source_idx] cell."""
    headings, sources = np.meshgrid(range(40), range(40), indexing="ij")
    return (sources - headings) % 40


def side_of_each_cell():
    """+1 where the source is to the left of the nose, -1 to the right, 0 dead ahead or behind."""
    relative = relative_idx_grid()
    return np.where((relative > 0) & (relative < 20), 1, np.where(relative > 20, -1, 0))


# AT13: the table files follow the contract

@pytest.mark.parametrize("table_id", ALL_TABLES)
def test_at13_committed_tables_load_and_are_well_formed(table_id):
    room_table = load_named_table(table_id)
    for values in (room_table.itd_us, room_table.ild_db):
        assert values.dtype == np.float32 and values.shape == (40, 40, 200)
        assert np.all(np.isfinite(values))
    assert np.max(np.abs(room_table.itd_us)) <= 1000

    rt60 = room_table.meta["rt60_measured_s"]
    if table_id == ECHO_FREE:
        assert rt60 is None
    else:
        assert rt60 > 0
    assert room_table.meta["source"] and all(len(entry["sha256"]) == 64 for entry in room_table.meta["source"])


def write_table(path, *, itd_us=None, ild_db=None, meta=None, drop=()):
    """A small table file for the error cases, with whatever is wrong with it."""
    itd_us = np.zeros((40, 40, 10), np.float32) if itd_us is None else itd_us
    ild_db = np.zeros((40, 40, 10), np.float32) if ild_db is None else ild_db
    good_meta = json.loads(str(np.load(TABLES_DIR / f"{ECHO_FREE}.npz")["meta_json"]))
    contents = dict(itd_us=itd_us, ild_db=ild_db, meta_json=json.dumps(good_meta | (meta or {})))
    for entry in drop:
        del contents[entry]
    np.savez(path, **contents)
    return path


def test_at13_bad_files_are_rejected(tmp_path):
    load_table(write_table(tmp_path / "good.npz"))
    with pytest.raises(ValueError, match="missing"):
        load_table(write_table(tmp_path / "no_ild.npz", drop=("ild_db",)))
    with pytest.raises(ValueError, match="shape"):
        load_table(write_table(tmp_path / "flat.npz", itd_us=np.zeros((4, 10), np.float32)))
    with pytest.raises(ValueError, match="schema_version"):
        load_table(write_table(tmp_path / "old.npz", meta={"schema_version": 1}))


def test_at13_u_picks_the_first_and_last_readings():
    room_table = load_named_table("t1__white50__kemar")
    assert room_table.reading(heading_idx=3, source_idx=8, burst_choice=0) == (
        float(room_table.itd_us[3, 8, 0]), float(room_table.ild_db[3, 8, 0]))
    just_below_one = np.nextafter(1.0, 0.0)
    assert room_table.reading(heading_idx=3, source_idx=8, burst_choice=just_below_one) == (
        float(room_table.itd_us[3, 8, 199]), float(room_table.ild_db[3, 8, 199]))
    with pytest.raises(ValueError):
        room_table.reading(heading_idx=-1, source_idx=8, burst_choice=0)


# AT4: in the echo-free room, only the direction relative to the nose matters

def test_at4_echo_free_depends_only_on_relative_direction():
    room_table = load_named_table(ECHO_FREE)
    relative = relative_idx_grid()
    itd_medians = np.median(room_table.itd_us, axis=2)
    ild_medians = np.median(room_table.ild_db, axis=2)
    for direction in range(40):
        cells = relative == direction
        assert np.ptp(itd_medians[cells]) <= 5
        assert np.ptp(ild_medians[cells]) <= 0.7


# AT6: each room's table is sound, compared with the echo-free table

@pytest.mark.parametrize("room", ROOMS)
def test_at6_each_room_is_sound(room):
    room_table = load_named_table(f"{room}__white50__kemar")
    echo_free = load_named_table(ECHO_FREE)
    side = side_of_each_cell()
    has_side = side != 0
    relative = relative_idx_grid()

    # ITD: nearly every cell within one sample of the echo-free value, and none clearly on the
    # wrong side of zero.
    itd_medians = np.median(room_table.itd_us, axis=2)
    echo_free_itd_medians = np.median(echo_free.itd_us, axis=2)
    within_one_sample = np.abs(itd_medians - echo_free_itd_medians) <= ONE_SAMPLE_US
    assert within_one_sample.mean() >= 0.95
    assert not np.any(has_side & (itd_medians * side < -ONE_SAMPLE_US))

    # ILD: at least 99% of cells on the correct side, and any failure within one turn of
    # directly behind.
    ild_medians = np.median(room_table.ild_db, axis=2)
    wrong_side = has_side & (ild_medians * side <= 0)
    assert 1 - wrong_side[has_side].mean() >= 0.99
    assert np.all(np.isin(relative[wrong_side], (19, 21)))


# AT16 item 5: the environment reads the right table entries

def small_table(table_id, offset):
    """A 40 × 40 × 10 table whose every entry says where it came from."""
    headings, sources, ks = np.meshgrid(range(40), range(40), range(10), indexing="ij")
    itd_us = (offset + headings * 10_000 + sources * 100 + ks).astype(np.float32)
    return RoomTable(table_id=table_id, itd_us=itd_us, ild_db=-itd_us, meta={}, sha256="")


def test_at16_readings_come_from_the_table_and_the_drawn_room():
    rooms = {"a": small_table("a", 0), "b": small_table("b", 1_000_000)}
    sound_environment = SoundEnvironment(
        training_rooms=rooms, test_rooms=rooms, settings=replace(SOUND_ENVIRONMENT.settings, sigma_us=0), seed=3, eval_seed=4,
    )
    for episode_idx in range(20):
        reading = sound_environment.reset(Split.TRAIN, episode_idx)
        draws = episode_draws(seed=3, split=Split.TRAIN, episode_idx=episode_idx, step_limit=50, n_rooms=2)
        hidden_state = sound_environment.hidden_state()
        assert hidden_state.room == ("a", "b")[draws.training_room_idx]

        for t, action in enumerate([Action.TURN_LEFT, Action.LISTEN], start=1):
            reading, _, _ = sound_environment.step(action)
            hidden_state = sound_environment.hidden_state()
            k = int(draws.burst_choice[t] * 10)
            expected = rooms[hidden_state.room].itd_us[hidden_state.heading_idx, hidden_state.source_idx, k]
            assert reading == (float(expected), -float(expected))


# SoundEnvironmentSpec

def test_spec_builds_on_the_training_and_test_rooms():
    sound_environment = SOUND_ENVIRONMENT.build(seed=0)
    sound_environment.reset(Split.TRAIN, 0)
    assert sound_environment.hidden_state().room in sound_environment.training_room_names
    sound_environment.reset(Split.TEST, 0, room="ho4__white50__kemar")
    # A training room isn't a test room.
    with pytest.raises(ValueError):
        sound_environment.reset(Split.TEST, 0, room="t4__white50__kemar")
    with pytest.raises(ValueError):
        replace(SOUND_ENVIRONMENT, training_rooms=("t1__white50__kemar", "t1__white50__kemar"))
