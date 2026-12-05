"""Export the spikes' nine head tables, in the spec's table file format, so the team can share them.

Spike-style tool (not project code). It copies values from the local spike caches; it recomputes
nothing. Output follows spec/components/interfaces.md section 3 (schema 2):

    itd_us   float32 (40, 40, 200)  [heading_idx][source_idx][k], 5 ms ITD, positive = source on the left
    ild_db   float32 (40, 40, 200)  same index, 50 ms ILD, positive = left ear louder
    meta_json                       table description, estimators, RT60, sources with SHA-256

Run from the repository root with the project's Python:
    .venv/bin/python spikes/shared_tables/export_tables.py
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "tables"

ROOMS_JSON = REPO / "spikes/head_ild_pilot/results/rooms.json"
HO4_JSON = REPO / "spikes/oq22_ho4/results/ho4_choice.json"

# project room name -> (spike table file, file holding the 50 ms ILD, key in rooms.json)
SOURCES = {
    "T1": (".cache/head_ild_pilot/table_T1.npz", ".cache/ild_window/ild_T1.npz", "T1"),
    "T2": (".cache/head_ild_pilot/table_T2.npz", ".cache/ild_window/ild_T2.npz", "T2"),
    "T3": (".cache/head_ild_pilot/table_T3.npz", ".cache/ild_window/ild_T3.npz", "T3"),
    "T4": (".cache/head_ild_pilot/table_T4.npz", ".cache/ild_window/ild_T4.npz", "T4"),
    "HO1": (".cache/head_ild_pilot/table_H1.npz", ".cache/ild_window/ild_H1.npz", "H1"),
    "HO2": (".cache/head_ild_pilot/table_H2.npz", ".cache/ild_window/ild_H2.npz", "H2"),
    "HO3": (".cache/head_ild_pilot/table_H3.npz", ".cache/ild_window/ild_H3.npz", "H3"),
    "HO4": (".cache/oq22_ho4/table_HO4.npz", ".cache/oq22_ho4/table_HO4.npz", None),
    "echofree": (".cache/head_ild_pilot/table_echo_free.npz", ".cache/ild_window/ild_echo_free.npz", None),
}

ESTIMATORS = (
    "Onset: first sample where the root-sum-square of both ears' RMS over the last 0.5 ms reaches 10% of "
    "its maximum, minus 0.5 ms. ITD: 5 ms Hann window from the onset; GCC-PHAT with the PHAT-weighted "
    "cross-spectrum kept from 200 Hz to 8 kHz; lag search +/-1 ms; 16x upsampling and a parabola fit; "
    "largest positive peak. ILD: 10*log10(E_left/E_right) over a 50 ms rectangular window from the same "
    "onset, all frequencies. Spec section 4.4."
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(name, spike_meta, rt60):
    room = spike_meta["room"]
    echo_free = name == "echofree"
    if not isinstance(room, dict):  # the echo-free table records only a name; it uses the training geometry
        room = {"size": [6.0, 5.0, 3.0], "head": [2.6, 2.2, 1.2]}
    desc = {
        "room": {
            "size_m": room.get("size", room.get("size_m")),
            "head_position_m": room.get("head", room.get("head_m")),
            "max_order": 0 if echo_free else int(spike_meta.get("early_max_order", 30)),
        },
        "receiver": {"kind": "kemar"},
        "source": {"distance_m": 1.75, "signal": "white_noise",
                   "burst_ms": int(spike_meta.get("burst_ms", 50)), "mic_snr_db": "none"},
        "grid": {"n_directions": 40},
        "estimator": {"onset_threshold": 0.10, "onset_rms_ms": 0.5, "onset_backoff_ms": 0.5,
                      "itd_window_ms": 5, "itd_taper": "hann", "itd_band_hz": [200, 8000],
                      "max_lag_us": 1000, "upsample": 16, "ild_window_ms": 50, "ild_taper": "rect"},
        "build": {"fs_hz": int(spike_meta.get("fs_hz", 48000)), "speed_of_sound_m_s": 343.0,
                  "readings_per_cell": int(spike_meta.get("k", 200)),
                  "seed": int(spike_meta.get("build_seed", 138))},
    }
    if not echo_free:
        desc["room"]["materials"] = room["materials"]
    return desc


def main():
    rooms = json.loads(ROOMS_JSON.read_text())
    ho4 = json.loads(HO4_JSON.read_text())
    OUT.mkdir(exist_ok=True)
    manifest = {}
    for name, (table_file, ild_file, key) in SOURCES.items():
        tpath, ipath = REPO / table_file, REPO / ild_file
        t = np.load(tpath, allow_pickle=False)
        itd = np.asarray(t["itd_us"], dtype=np.float32)
        ild = np.asarray(np.load(ipath, allow_pickle=False)["ild_w50"], dtype=np.float32)
        for label, a in (("itd_us", itd), ("ild_db", ild)):
            if a.shape != (40, 40, 200) or not np.isfinite(a).all():
                sys.exit(f"{name}: {label} has shape {a.shape} or non-finite values")
        spike_meta = json.loads(str(t["meta_json"]))
        if name == "echofree":
            rt60, octaves = None, None
        elif name == "HO4":
            rt60, octaves = ho4["rt60_500_4k_s"], ho4["rt60_by_octave_s"]
        else:
            rt60, octaves = rooms[key]["rt60_500_4k_s"], rooms[key]["rt60_by_octave_s"]
        table_id = f"{name.lower()}__white50__kemar"
        sources = sorted({table_file, ild_file})
        meta = {
            "schema_version": 2,
            "table_id": table_id,
            "config": describe(name, spike_meta, rt60),
            "estimators": ESTIMATORS,
            "rt60_measured_s": rt60,
            "rt60_by_octave_s": octaves,
            "max_lag_us": 1000.0,
            "versions": "not recorded by the spikes; built with pyroomacoustics 0.10.1",
            "source": [{"path": p, "sha256": sha256(REPO / p)} for p in sources],
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        out = OUT / f"{table_id}.npz"
        np.savez(out, itd_us=itd, ild_db=ild, meta_json=np.array(json.dumps(meta)))
        manifest[table_id] = {"sha256": sha256(out), "rt60_measured_s": rt60}
        print(f"{table_id:28s} {out.stat().st_size / 1e6:5.2f} MB  rt60 {rt60}")
    # The manifest leaves out created_utc, so it only changes when the tables' contents change.
    (OUT / "MANIFEST.json").write_text(json.dumps(
        {k: {"rt60_measured_s": v["rt60_measured_s"]} for k, v in manifest.items()}, indent=1) + "\n")


if __name__ == "__main__":
    main()
