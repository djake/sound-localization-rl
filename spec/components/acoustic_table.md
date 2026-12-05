# Component: lookup tables

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §4.2–§4.4, §4.12, §5, tests AT4–AT6 and AT20, and [interfaces.md](interfaces.md) §3.

**Modules:** `soundloc/table.py`, `tools/convert_spike_tables.py`.

## What this component is for

The agent's readings are drawn from one lookup table per room (§4.4). **The project does not build these tables; it reuses the nine the spikes built (D50).** They were made with exactly the receiver, estimators, rooms, and settings the spec describes: the KEMAR head, the onset rule, 5 ms ITD, 50 ms ILD, K = 200, build seed 138, and the 100 ms shortcut with reflection order 30. In the spikes they passed the room checks. This component converts them to the spec's file format, verifies them, and loads them.

Anything marked **New** was first written down here and especially needs review.

## 1. Where the tables come from

| Room | ITD | 50 ms ILD | Built by |
|---|---|---|---|
| T1–T4, HO1–HO3, echo-free | `.cache/head_ild_pilot/table_<name>.npz` (`itd_us`) | `.cache/ild_window/ild_<name>.npz` (`ild_w50`) | `spikes/head_ild_pilot/build_tables.py`, then `spikes/ild_window/build_windows.py` |
| HO4 | `.cache/oq22_ho4/table_HO4.npz` (`itd_us`) | the same file (`ild_w50`) | `spikes/oq22_ho4/build_ho4.py` |

The spike names H1–H3 are HO1–HO3 here. The spike scripts in the repo are the record of how each table was made.

**These caches are not in git.** They exist on Harris's laptop, where the build runs. The converted tables are about 3 MB each, small enough to share with the team by hand if needed.

## 2. The converter (`tools/convert_spike_tables.py`)

```
python tools/convert_spike_tables.py --out .cache/tables
```

For each of the nine rooms it:
1. Reads `itd_us` and the 50 ms ILD from the files above, and checks their shape (40, 40, 200) and that every value is finite.
2. Writes `<table_id>.npz` in the format of [interfaces.md](interfaces.md) §3, with `ild_db` set to the 50 ms ILD. `meta_json` records the room's materials and geometry from the spike file's metadata, the estimator description from spec §4.4, the measured RT60 from the spike results, and `source`: each spike file's path and SHA-256.
3. Prints each table's SHA-256.

It copies values; it never recomputes them. Running it twice gives identical tables.

## 3. Verification

Run once, on the converted tables, before they are used:
- **AT4** on the echo-free table.
- **AT5** on the echo-free table. It needs the raw KEMAR values read with the same estimator, so it may import the spike's estimator (`spikes/head_ild_pilot/common.py`). This is the only place project code touches spike code.
- **AT6** for each of the eight rooms with reflections.
- **AT13.**

The results are saved as `.cache/tables/verification.json` and pasted into the PR. The spikes already reported these passing; this run confirms the converted files.

## 4. Table loader (`soundloc/table.py`)

```python
table = load_table(path)      # table.itd_us, table.ild_db, table.meta, table.sha256
table.reading(heading_idx=h, source_idx=s, u=u)   # (itd_us[h][s][k], ild_db[h][s][k]), k = floor(u · K)
```

`load_table` checks the file against [interfaces.md](interfaces.md) §3 and raises `ValueError` with a clear message if anything is missing or the wrong shape or type.

## 5. If new rooms are ever needed

Building a table means running the spike pipeline: about 17–21 core-minutes per room with named materials (§4.12). A table builder in `soundloc/` would be a new task, specified then. The settings in spec §4.2–§4.4 and §4.12 say what it must reproduce.

## Acceptance tests

AT4–AT6 and AT20 in spec.md §6 apply to the converted tables.

### AT13. The table file follows the contract
- **Covers:** the converter's output and `load_table`
- **Pass:**
  1. Every converted table loads with `allow_pickle=False` and passes `load_table`.
  2. `itd_us` and `ild_db` are float32 with shape (40, 40, 200), every value is finite, and no ITD exceeds 1,000 µs in size.
  3. `meta_json` has every key listed in [interfaces.md](interfaces.md) §3, and `rt60_measured_s` is positive for every room except echo-free.
  4. `itd_us` and `ild_db` equal the source spike arrays exactly.
  5. `load_table` raises `ValueError` for a file with a missing entry, a wrong shape, or a wrong `schema_version`.
  6. `table.reading(…, u=0)` returns reading 0, and `u` just below 1 returns reading 199, for both cues.

Retired with the table builder (D50): AT1, AT10, AT11, AT12, AT21. Their IDs are not reused.

## Out of scope

- Building new tables (§5).
- Adding the internal noise. The environment does that at run time.
- Figures comparing tables (E0). Those belong to the analysis component.
