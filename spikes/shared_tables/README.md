# Shared head tables

The nine lookup tables the project uses, so every teammate has them without rebuilding. They are the tables the spikes built, copied unchanged into the spec's file format (`spec/components/interfaces.md` §3, schema 2), as decided in D50.

| File | Room | RT60 (s, 500 Hz–4 kHz) |
|---|---|---|
| `t1__white50__kemar.npz` … `t4__white50__kemar.npz` | Training rooms T1–T4 | 0.19, 0.41, 0.60, 0.72 |
| `ho1__white50__kemar.npz` … `ho4__white50__kemar.npz` | Held-out rooms HO1–HO4 (spike names H1–H3, and HO4) | 0.22, 0.55, 0.41, 0.71 |
| `echofree__white50__kemar.npz` | Echo-free reference | — |

Each file holds:
- `itd_us`: 5 ms ITD, float32 (40, 40, 200), indexed `[heading_idx][source_idx][k]`, positive when the source is on the left.
- `ild_db`: 50 ms ILD, the same shape and index, positive when the left ear is louder.
- `meta_json`: the table description, estimators, measured RT60, and the SHA-256 of each spike file it came from.

Load with `np.load(path, allow_pickle=False)`. About 2.6 MB each.

**Where they came from.** `spikes/head_ild_pilot/` built T1–T4, HO1–HO3, and echo-free. `spikes/ild_window/` added the 50 ms ILD. `spikes/oq22_ho4/` built HO4. `export_tables.py` copies the values from those spikes' local caches and recomputes nothing; it only runs on a machine that has the caches.

**Head model.** MIT KEMAR, normal pinna (Gardner & Martin, 1994), through pyroomacoustics. Free to use if cited.
