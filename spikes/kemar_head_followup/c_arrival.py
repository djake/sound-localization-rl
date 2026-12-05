"""Part C, step 1: where exactly does the direct sound arrive in the simulated responses?

Echo-free responses (max_order=0), heading 0, all 40 source directions, both
receivers. For each ear: the sample of the largest value ("peak") and the
first sample that reaches 10% of that ear's peak ("onset"). Everything is
reported relative to emission (sample 0) and relative to the geometric travel
time from the source to the head center, DIST / C * FS = 244.9 samples.

Writes c_arrival.json. A few seconds.
"""
import json

from common import *  # noqa: F401,F403

GEOM = DIST / C * FS  # 244.898 samples


def onset_and_peak(h, frac=0.1):
    a = np.abs(h)
    return int(np.argmax(a >= frac * a.max())), int(np.argmax(a))


if __name__ == "__main__":
    hrtf = load_hrtf("slab")
    out = {"geometric_travel_samples": GEOM, "geometric_travel_ms": GEOM / FS * 1e3,
           "pyroomacoustics_fixed_delay_samples": FDL2}
    for model in ("points", "head"):
        room = build_room(model, 0, 0, hrtf=hrtf)
        room.compute_rir()
        on = np.array([[onset_and_peak(room.rir[m][s])[0] for m in range(2)] for s in range(N_DIR)])
        pk = np.array([[onset_and_peak(room.rir[m][s])[1] for m in range(2)] for s in range(N_DIR)])
        near_on, far_on = on.min(1), on.max(1)
        near_pk, far_pk = pk.min(1), pk.max(1)
        out[model] = {
            "near_ear_onset_sample_min_max": [int(near_on.min()), int(near_on.max())],
            "far_ear_onset_sample_min_max": [int(far_on.min()), int(far_on.max())],
            "near_ear_peak_sample_min_max": [int(near_pk.min()), int(near_pk.max())],
            "far_ear_peak_sample_min_max": [int(far_pk.min()), int(far_pk.max())],
            "earliest_onset_after_geometric_samples": float(near_on.min() - GEOM),
            "earliest_peak_after_geometric_samples": float(near_pk.min() - GEOM),
            "front_source_onset_peak": [int(on[0, 0]), int(pk[0, 0])],
            "onset_L_by_direction": on[:, 0].tolist(), "onset_R_by_direction": on[:, 1].tolist(),
            "peak_L_by_direction": pk[:, 0].tolist(), "peak_R_by_direction": pk[:, 1].tolist(),
        }
        print(model, {k: v for k, v in out[model].items() if "by_direction" not in k})

    # the delay built into the KEMAR measurements themselves (48 kHz copy)
    ir = hrtf.impulse_responses
    col = np.rad2deg(hrtf.source_locs[1])
    hz = np.where(np.abs(col - 90) < 0.5)[0]
    on = np.array([[onset_and_peak(ir[i, m])[0] for m in range(2)] for i in hz])
    pk = np.array([[onset_and_peak(ir[i, m])[1] for m in range(2)] for i in hz])
    out["kemar_data_itself"] = {
        "near_ear_onset_sample_min_max": [int(on.min(1).min()), int(on.min(1).max())],
        "near_ear_peak_sample_min_max": [int(pk.min(1).min()), int(pk.min(1).max())],
        "far_ear_peak_sample_min_max": [int(pk.max(1).min()), int(pk.max(1).max())],
    }
    print("kemar data", out["kemar_data_itself"])

    # Window start used by c_onset.py for the "known emission time" placement:
    # just before the earliest onset over all directions, per receiver.
    out["known_start_sample"] = {
        "points": int(np.floor(GEOM + FDL2 - (B / 2) / C * FS)) - 2,
        "head": int(out["head"]["near_ear_onset_sample_min_max"][0]) - 2,
    }
    print(out["known_start_sample"])

    # How long after the direct sound does the first echo arrive? (first-order images)
    gap = []
    for s in range(N_DIR):
        p = src_pos(s)
        direct = np.linalg.norm(p - HEAD)
        imgs = []
        for ax in range(3):
            for wall in (0.0, ROOM[ax]):
                q = p.copy()
                q[ax] = 2 * wall - q[ax]
                imgs.append(np.linalg.norm(q - HEAD))
        gap.append((min(imgs) - direct) / C * 1e3)
    out["first_echo_after_direct_ms"] = {"min": float(min(gap)), "max": float(max(gap)),
                                         "median": float(np.median(gap)),
                                         "by_direction": np.round(gap, 2).tolist()}
    print("first echo after direct (ms): min %.2f median %.2f max %.2f" % (min(gap), np.median(gap), max(gap)))
    json.dump(out, open(OUT / "c_arrival.json", "w"), indent=1)
