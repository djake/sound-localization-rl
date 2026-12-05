"""Record HO4's choice and re-measure its RT60 with the pilot's rooms_rt60.measure (omni mic at
the head, 8 source directions, order 60, octave T30s), plus Sabine per octave. ~10 s.

    .venv/bin/python spikes/oq22_ho4/measure_rt60.py [candidate_key]

The candidate (default c43) is taken from results/room_search_ho4.json or room_hand_ho4.json.
Writes results/ho4_choice.json (materials + measured RT60), which common_o.py reads.
"""
import json
import sys

from common_o import *  # noqa: F401,F403
import common_o

if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else "c43"
    cands = json.load(open(RESULTS / "room_search_ho4.json"))["candidates"] + \
        json.load(open(RESULTS / "room_hand_ho4.json"))["candidates"]
    c = next(x for x in cands if x["key"] == key)
    mats = c["materials"]
    assert not set(mats.values()) & set(common_o.USED_MATERIALS)
    pc.ROOMS["HO4"] = dict(kind="heldout", size=pc.BASE_SIZE, head=pc.BASE_HEAD, key=key, materials=mats)
    from rooms_rt60 import measure, sabine
    r = measure("HO4", 60)
    out = dict(candidate=key, materials=mats, size_m=pc.BASE_SIZE, head_m=pc.BASE_HEAD,
               rt60_500_4k_s=r["rt60_500_4k_s"], rt60_broadband_s=r["rt60_s"],
               rt60_by_octave_s=r["rt60_by_octave_s"],
               sabine_by_octave_s={str(k): round(v, 3) for k, v in sabine("HO4").items()},
               excluded_materials=common_o.USED_MATERIALS,
               t4_for_comparison=json.load(open(PILOT / "results" / "rooms.json"))["T4"]["rt60_by_octave_s"])
    json.dump(out, open(RESULTS / "ho4_choice.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "excluded_materials"}, indent=1))
