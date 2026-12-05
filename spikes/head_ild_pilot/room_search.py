"""Search for wall-material sets whose measured mid-band RT60 hits a target. ~3 min, 5 workers.

Image-source shoeboxes are not diffuse: if one pair of parallel surfaces is much harder than
the rest, sound bounces between them (flutter) and the decay is far slower than Sabine
predicts (first try: Sabine 0.20 s, measured 1.1-1.3 s). So candidates draw floor, ceiling,
the x-walls and the y-walls from materials with similar mid-band absorption.
RT60 'mid' = mean of the 500 Hz and 1 kHz octave T30 (ISO 3382 T_mid). Writes
results/room_search.json. Selection is done by hand from that file (see RESULTS.md).
"""
import json
import multiprocessing as mp
import sys

sys.path.insert(0, ".")
from common import *  # noqa
import common
from rooms_rt60 import measure

MATS = [m for cat in pra.materials_data["absorption"].values() for m in cat]


def mid_abs(m):
    c = pra.materials_data
    for cat in c["absorption"].values():
        if m in cat:
            co = cat[m]["coeffs"]
            return 0.5 * (co[2] + co[3])


def job(args):
    key, mats, size, head = args
    common.ROOMS[key] = dict(kind="x", size=size, head=head, materials=mats)
    r = measure(key, 60)
    mid = 0.5 * (r["rt60_by_octave_s"]["500"] + r["rt60_by_octave_s"]["1000"])
    return key, mats, size, head, mid, r


if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    absd = {m: mid_abs(m) for m in MATS}
    jobs = []
    for i in range(n):
        a = rng.uniform(0.12, 0.75)                 # target mean absorption
        pool = [m for m in MATS if a / 1.4 <= absd[m] <= a * 1.4]
        if len(pool) < 3:
            continue
        f, c, wx, wy, wy2 = (pool[j] for j in rng.integers(0, len(pool), 5))
        mats = dict(floor=f, ceiling=c, west=wx, east=wx, south=wy, north=wy2)
        small = i % 4 == 3
        size = [5.2, 4.4, 2.7] if small else BASE_SIZE
        head = [2.4, 2.1, 1.3] if small else BASE_HEAD
        jobs.append((f"c{i}", mats, size, head))
    out = []
    with mp.get_context("spawn").Pool(5) as p:
        for key, mats, size, head, mid, r in p.imap_unordered(job, jobs):
            out.append(dict(key=key, materials=mats, size=size, head=head, rt60_mid_s=mid,
                            rt60_broadband_s=r["rt60_s"], by_octave=r["rt60_by_octave_s"]))
            print(key, round(mid, 3), size[0], flush=True)
    json.dump(out, open(RESULTS / "room_search.json", "w"), indent=1)
