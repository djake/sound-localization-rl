"""Search for HO4's wall materials. ~2-3 min on 5 workers.

    .venv/bin/python spikes/oq22_ho4/room_search_ho4.py [n_candidates] [seed]

Same approach as spikes/head_ild_pilot/room_search.py, restricted to HO4's requirements
(spec 4.2): training geometry (6 x 5 x 3 m, head (2.6, 2.2, 1.2) m), only named materials
that no T1-T4 / HO1-HO3 room uses, measured RT60 (mean of the 500 Hz-4 kHz octave T30s)
>= 0.6 s, aiming for 0.65-0.8 s. Absorption is balanced across surfaces (each surface's
500 Hz-4 kHz mean absorption within a factor 1.5 of a drawn target), because unbalanced sets
flutter and measure 4-6x Sabine (pilot). RT60 measured as in the pilot's rooms_rt60.py:
omni mic at the head, 8 source directions at 1.75 m, image-source order 60, T30 per octave.
Writes results/room_search_ho4.json.
"""
import json
import sys
import time
from multiprocessing import get_context

from common_o import *  # noqa: F401,F403
import common_o

pra = pc.pra


def band_abs(m):
    for cat in pra.materials_data["absorption"].values():
        if m in cat:
            co = cat[m]["coeffs"]
            return float(np.mean(co[2:6]))       # 500 Hz - 4 kHz


def job(args):
    key, mats = args
    from rooms_rt60 import measure               # pilot's measurement, unchanged
    pc.ROOMS[key] = dict(kind="x", size=pc.BASE_SIZE, head=pc.BASE_HEAD, materials=mats)
    t0 = time.process_time()
    r = measure(key, 60)
    return key, mats, r, time.process_time() - t0


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    mats_all = [m for cat in pra.materials_data["absorption"].values() for m in cat]
    free = [m for m in mats_all if m not in common_o.USED_MATERIALS]
    absd = {m: band_abs(m) for m in free}
    jobs = []
    for i in range(n):
        a = rng.uniform(0.12, 0.35)
        pool = [m for m in free if a / 1.5 <= absd[m] <= a * 1.5]
        if len(pool) < 2:
            continue
        f, c, wx, wy, wy2 = (pool[j] for j in rng.integers(0, len(pool), 5))
        jobs.append((f"c{i}", dict(floor=f, ceiling=c, west=wx, east=wx, south=wy, north=wy2)))
    out = []
    t0 = time.perf_counter()
    with get_context("spawn").Pool(5) as p:
        for key, mats, r, cpu in p.imap_unordered(job, jobs):
            out.append(dict(key=key, materials=mats, rt60_500_4k_s=r["rt60_500_4k_s"], rt60_broadband_s=r["rt60_s"],
                            by_octave=r["rt60_by_octave_s"], cpu_s=cpu,
                            band_abs={k: round(absd[v], 3) for k, v in mats.items()}))
            print(key, round(r["rt60_500_4k_s"], 3), mats, flush=True)
    res = dict(used_materials_excluded=common_o.USED_MATERIALS, n_free_materials=len(free), candidates=out,
               cpu_min=sum(o["cpu_s"] for o in out) / 60, wall_min=(time.perf_counter() - t0) / 60)
    json.dump(res, open(RESULTS / "room_search_ho4.json", "w"), indent=1)
    ok = sorted([o for o in out if 0.65 <= o["rt60_500_4k_s"] <= 0.8], key=lambda o: o["rt60_500_4k_s"])
    print(f"{len(ok)} candidates in 0.65-0.8 s; cpu {res['cpu_min']:.1f} min")
