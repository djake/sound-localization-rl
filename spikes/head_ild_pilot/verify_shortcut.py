"""Check the 100 ms shortcut with frequency-dependent materials (it was verified only for a
single-band room in spikes/kemar_head_followup): early responses vs the full computation at
the same reflection order, for a few cells of two rooms. Writes results/verify_shortcut.json.
"""
import json
import resource
import time

from common import *  # noqa

out = {}
hrtf = load_hrtf()
for name in ("T4_live", "H3_small"):
    for h, srcs in ((0, [0, 13]), (17, [5, 30])):
        t0 = time.perf_counter()
        early, n_img = early_head_rirs(name, h, hrtf, srcs)
        te = time.perf_counter() - t0
        room = make_room(name, EARLY_MAX_ORDER)
        for s in srcs:
            room.add_source(src_pos(name, s))
        rot = Rotation3D([AZ[h]], "z", degrees=True)
        room.add_microphone(head_pos(name), directivity=hrtf.get_mic_directivity("left", orientation=rot))
        room.add_microphone(head_pos(name), directivity=hrtf.get_mic_directivity("right", orientation=rot))
        t0 = time.perf_counter()
        room.compute_rir()
        tf = time.perf_counter() - t0
        full = np.zeros_like(early)
        for m in range(2):
            for i in range(len(srcs)):
                r = room.rir[m][i][:WIN]
                full[i, m, :len(r)] = r
        key = f"{name}_h{h}"
        out[key] = dict(max_abs_diff=float(np.abs(full - early).max()), peak=float(np.abs(full).max()),
                        early_s=te, full_s=tf, n_images_kept=n_img,
                        n_images_total=int(sum(s.images.shape[1] for s in room.sources)))
        print(key, out[key], flush=True)
out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
json.dump(out, open(RESULTS / "verify_shortcut.json", "w"), indent=1)
print(out["peak_rss_gb"])
