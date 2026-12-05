"""Measured RT60 of every room, broadband and per octave band. ~1-2 min.

RT60 is a property of the room, so it is measured with an omnidirectional point mic
at the head position (no head), 8 source directions (every 5th grid direction) at
1.75 m, full-length image-source responses at a high reflection order, and
pyroomacoustics' Schroeder fit with decay_db=30 (T30 extrapolated to 60 dB).
Writes results/rooms.json.

    .venv/bin/python spikes/head_ild_pilot/rooms_rt60.py [max_order]
"""
import json
import sys
import time

from scipy.signal import butter, sosfiltfilt

from common import *  # noqa: F401,F403
from pyroomacoustics.experimental.rt60 import measure_rt60

OCTAVES = [125, 250, 500, 1000, 2000, 4000, 8000]


def sabine(name):
    cfg = ROOMS[name]
    lx, ly, lz = cfg["size"]
    area = {"west": ly * lz, "east": ly * lz, "south": lx * lz, "north": lx * lz,
            "floor": lx * ly, "ceiling": lx * ly}
    centers = pra.materials_data["center_freqs"]
    out = {}
    for fc in OCTAVES:
        a_tot = 0.0
        for wall, mat in cfg["materials"].items():
            m = pra.Material(mat)
            coeffs = list(m.energy_absorption["coeffs"])
            # some materials list 6 bands (125 Hz - 4 kHz); hold the last value for 8 kHz
            i = centers.index(fc) if fc in centers else len(coeffs) - 1
            a_tot += area[wall] * coeffs[min(i, len(coeffs) - 1)]
        out[fc] = 0.161 * lx * ly * lz / a_tot
    return out


def measure(name, max_order):
    room = make_room(name, max_order)
    srcs = list(range(0, N_DIR, 5))
    for s in srcs:
        room.add_source(src_pos(name, s))
    room.add_microphone(head_pos(name))
    t0 = time.perf_counter()
    room.compute_rir()
    t = time.perf_counter() - t0
    broad, bands = [], {fc: [] for fc in OCTAVES}
    for i in range(len(srcs)):
        h = np.asarray(room.rir[0][i], float)
        broad.append(measure_rt60(h, fs=FS, decay_db=30))
        for fc in OCTAVES:
            lo, hi = fc / np.sqrt(2), min(fc * np.sqrt(2), 0.45 * FS)
            sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
            bands[fc].append(measure_rt60(sosfiltfilt(sos, h), fs=FS, decay_db=30))
    oct_mean = {fc: float(np.mean(v)) for fc, v in bands.items()}
    return {"rt60_500_4k_s": float(np.mean([oct_mean[f] for f in (500, 1000, 2000, 4000)])),
            "rt60_s": float(np.mean(broad)), "rt60_min_max_s": [float(min(broad)), float(max(broad))],
            "rt60_by_octave_s": {str(fc): float(np.mean(v)) for fc, v in bands.items()},
            "rir_len_s": len(room.rir[0][0]) / FS, "compute_s": t, "max_order": max_order}


if __name__ == "__main__":
    mo = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    out = {}
    for name, cfg in ROOMS.items():
        m = measure(name, mo)
        m.update(kind=cfg["kind"], size_m=cfg["size"], head_m=cfg["head"], materials=cfg["materials"],
                 sabine_by_octave_s={str(k): round(v, 3) for k, v in sabine(name).items()})
        out[name] = m
        print(f"{name:4s} RT60(0.5-4k) {m['rt60_500_4k_s']:.3f} broadband {m['rt60_s']:.3f} s  octaves "
              + " ".join(f"{float(v):.2f}" for v in m["rt60_by_octave_s"].values())
              + f"  sabine1k {m['sabine_by_octave_s']['1000']:.2f}  ({m['compute_s']:.1f} s, len {m['rir_len_s']:.2f} s)",
              flush=True)
    if len(sys.argv) <= 2:
        json.dump(out, open(RESULTS / "rooms.json", "w"), indent=1)
