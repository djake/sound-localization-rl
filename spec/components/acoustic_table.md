# Component: lookup tables

*Status: Draft, written ahead of the Frozen step (D23). Do not build from this file until the sections it depends on are Frozen.*

**Depends on:** [spec.md](../spec.md) §4.2–§4.4, §4.12, §5, tests AT4–AT6 and AT20, and [interfaces.md](interfaces.md) §3.

**Modules:** `soundloc/table.py`. The tables themselves are committed in `spikes/shared_tables/tables/`.

## What this component is for

The agent's readings are drawn from one lookup table per room (§4.4). **The project does not build these tables; it uses the nine the spikes built (D50), committed in the project's file format (D55).** They were made with exactly the receiver, estimators, rooms, and settings the spec describes: the KEMAR head, the onset rule, 5 ms ITD, 50 ms ILD, K = 200, build seed 138, and the 100 ms shortcut with reflection order 30. In the spikes they passed the room checks. This component verifies them and loads them.

Anything marked **New** was first written down here and especially needs review.

## 1. The tables

`spikes/shared_tables/tables/<table_id>.npz`, one per room, in the format of [interfaces.md](interfaces.md) §3. About 2.6 MB each, 23 MB in all, so every teammate has them.

| Table | Room | Built by |
|---|---|---|
| `t1__white50__kemar` … `t4__white50__kemar` | T1–T4 | `spikes/head_ild_pilot/`, with the 50 ms ILD from `spikes/ild_window/` |
| `ho1__white50__kemar` … `ho3__white50__kemar` | HO1–HO3 (spike names H1–H3) | the same |
| `ho4__white50__kemar` | HO4 | `spikes/oq22_ho4/` |
| `echofree__white50__kemar` | Echo-free | `spikes/head_ild_pilot/`, `spikes/ild_window/` |

## 2. How they were made shareable

`spikes/shared_tables/export_tables.py` copied the values unchanged from the spikes' local caches into this format, and recorded in each `meta_json` the room description, the estimators, the measured RT60, and the SHA-256 of each spike file it came from. It was checked to give arrays identical to the spikes'. It only runs on a machine with those caches, and the build doesn't need to run it again.

## 3. Verification

Run once, on the committed tables, before they are used:
- **AT4** on the echo-free table.
- **AT5** on the echo-free table. It needs the raw KEMAR values read with the same estimator, so it may import the spike's estimator (`spikes/head_ild_pilot/common.py`). This is the only place project code touches spike code. It needs pyroomacoustics and the KEMAR file, which downloads automatically on first use (about 125 MB).
- **AT6** for each of the eight rooms with reflections.
- **AT13.**

The results are saved as `.cache/verification.json` and pasted into the PR. The spikes already reported these passing; this run confirms the committed files.

## 4. Table loader (`soundloc/table.py`)

```python
room_table = load_table(path)                  # a RoomTable: .itd_us, .ild_db, .meta, .sha256
room_table = load_named_table("t1__white50__kemar")   # the same, from spikes/shared_tables/tables/, loaded once per process
room_table.reading(heading_idx=h, source_idx=s, burst_choice=b)  # (itd_us[h][s][k], ild_db[h][s][k]), k = floor(b · K)
```

`load_table` checks the file against [interfaces.md](interfaces.md) §3 and raises `ValueError` with a clear message if anything is missing or the wrong shape or type. A `RoomTable` implements the `AcousticFrontEnd` protocol, and its arrays are read-only.

## 5. If new rooms are ever needed

Building a table means running the spike pipeline: about 17–21 core-minutes per room with named materials (§4.12). A table builder in `soundloc/` would be a new task, specified then. The settings in spec §4.2–§4.4 and §4.12 say what it must reproduce.

## Acceptance tests

AT4–AT6 and AT20 in spec.md §6 apply to the committed tables.

### AT13. The table file follows the contract
- **Covers:** the committed tables and `load_table`
- **Pass:**
  1. Every committed table loads with `allow_pickle=False` and passes `load_table`.
  2. `itd_us` and `ild_db` are float32 with shape (40, 40, 200), every value is finite, and no ITD exceeds 1,000 µs in size.
  3. `meta_json` has every key listed in [interfaces.md](interfaces.md) §3, and `rt60_measured_s` is positive for every room except echo-free.
  4. Each table's `meta_json.source` names the spike files it came from, with their SHA-256.
  5. `load_table` raises `ValueError` for a file with a missing entry, a wrong shape, or a wrong `schema_version`.
  6. `table.reading(…, burst_choice=0)` returns reading 0, and `burst_choice` just below 1 returns reading 199, for both cues.

Retired with the table builder (D50): AT1, AT10, AT11, AT12, AT21. Their IDs are not reused.

## Out of scope

- Building new tables (§5).
- Adding the internal noise. The environment does that at run time.
- Figures comparing tables (E0). Those belong to the analysis component.
