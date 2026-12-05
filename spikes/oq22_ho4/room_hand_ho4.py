"""Hand-made HO4 candidates with three or more materials and a flatter octave profile than the
random search's two-material sets. ~30 s on 5 workers. Same measurement as room_search_ho4.py.

    .venv/bin/python spikes/oq22_ho4/room_hand_ho4.py
Writes results/room_hand_ho4.json.
"""
import json
from multiprocessing import get_context

from common_o import *  # noqa: F401,F403
import common_o
from room_search_ho4 import band_abs, job


def m(floor, ceiling, x, south, north):
    return dict(floor=floor, ceiling=ceiling, west=x, east=x, south=south, north=north)


CS, WL, CW, FA, MG = "carpet_soft_10mm", "wooden_lining", "chairs_wooden", "fibre_absorber_2", "microperforated_glass_sheets"
HAND = {
    "h1": m(CS, WL, CW, CS, FA), "h2": m(CS, FA, WL, WL, WL), "h3": m(CS, MG, WL, CS, CS),
    "h4": m(CS, CS, WL, CS, CS), "h5": m("linoleum_on_concrete", FA, CS, CS, CS),
    "h6": m(CS, "carpet_6mm_open_cell_foam", WL, WL, WL), "h7": m(CS, MG, CS, WL, CS),
    "h8": m(CS, FA, CS, CW, WL), "h9": m(CS, FA, WL, CS, WL), "h10": m(CS, MG, WL, WL, CS),
    "h11": m(CS, FA, CW, CW, CS), "h12": m(MG, FA, WL, CS, CS),
    # second round, around h8 (0.83 s, flat octaves) and h7 (0.59 s)
    "h13": m(CS, FA, CS, CS, WL), "h14": m(CS, FA, CS, CW, CS), "h15": m(CS, FA, CS, CS, CW),
    "h16": m(CS, MG, CS, CW, WL), "h17": m(CS, FA, CS, WL, CS), "h18": m(CS, FA, CS, CW, MG),
    # third round: one y-wall between h8 and h14
    "h19": m(CS, FA, CS, CW, "ceiling_metal_panel"), "h20": m(CS, FA, CS, WL, "ceiling_metal_panel"),
    "h21": m(CS, FA, CS, CW, FA), "h22": m(CS, MG, CS, CW, "ceiling_metal_panel"),
}

if __name__ == "__main__":
    for k, v in HAND.items():
        assert not set(v.values()) & set(common_o.USED_MATERIALS), k
    out = []
    with get_context("spawn").Pool(5) as p:
        for key, mats, r, cpu in p.imap_unordered(job, list(HAND.items())):
            out.append(dict(key=key, materials=mats, rt60_500_4k_s=r["rt60_500_4k_s"], rt60_broadband_s=r["rt60_s"],
                            by_octave=r["rt60_by_octave_s"], cpu_s=cpu,
                            band_abs={k: round(band_abs(v), 3) for k, v in mats.items()}))
            print(key, round(r["rt60_500_4k_s"], 3), [round(x, 2) for x in r["rt60_by_octave_s"].values()], flush=True)
    json.dump(dict(candidates=out, cpu_min=sum(o["cpu_s"] for o in out) / 60),
              open(RESULTS / "room_hand_ho4.json", "w"), indent=1)
