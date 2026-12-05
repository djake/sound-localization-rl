"""Hand-made candidate material sets, measured like room_search.py (5 workers, ~1 min).
Summary RT60 = mean of the 500 Hz-4 kHz octave T30s (where a white-noise burst has its
energy). Writes results/room_hand.json."""
import json, multiprocessing as mp, sys
sys.path.insert(0, ".")
from common import *  # noqa
from room_search import job
B, BH, S, SH = BASE_SIZE, BASE_HEAD, [5.2, 4.4, 2.7], [2.4, 2.1, 1.3]
def m(f, c, wx, wy, wy2=None):
    return dict(floor=f, ceiling=c, west=wx, east=wx, south=wy, north=wy2 or wy)
C = {
 "t1a": (m("perforated_veneered_chipboard", "mineral_wool_50mm_40kgm3", "curtains_cotton_0.5", "chairs_upholstered_leather", "carpet_hairy"), B, BH),
 "t1b": (m("carpet_cotton", "ceiling_melamine_foam", "curtains_cotton_0.5", "curtains_fabric"), B, BH),
 "t2a": (m("ceiling_fissured_tile", "audience_0.72_m2", "facing_brick", "orchestra_1.5_m2", "facing_brick"), B, BH),
 "t2b": (m("carpet_6mm_closed_cell_foam", "acoustical_plaster_25mm", "facing_brick", "curtains_velvet"), B, BH),
 "t2c": (m("carpet_tufted_9m", "acoustical_plaster_25mm", "facing_brick", "facing_brick"), B, BH),
 "t3a": (m("carpet_6mm_closed_cell_foam", "cocos_fibre_roll_29mm", "carpet_hairy", "smooth_brickwork_10mm_pointing"), B, BH),
 "t3b": (m("carpet_soft_10mm", "cocos_fibre_roll_29mm", "smooth_brickwork_10mm_pointing", "facing_brick"), B, BH),
 "t3c": (m("carpet_6mm_closed_cell_foam", "carpet_soft_10mm", "smooth_brickwork_10mm_pointing", "smooth_brickwork_10mm_pointing"), B, BH),
 "t4a": (m("carpet_thin", "felt_5mm", "smooth_brickwork_10mm_pointing", "chairs_unoccupied_plastic", "smooth_brickwork_10mm_pointing"), B, BH),
 "t4b": (m("carpet_thin", "felt_5mm", "smooth_brickwork_10mm_pointing", "smooth_brickwork_10mm_pointing"), B, BH),
 "t4c": (m("chairs_unoccupied_plastic", "felt_5mm", "smooth_brickwork_10mm_pointing", "chairs_wooden"), B, BH),
 "h1a": (m("carpet_1.35_kg_m2", "ceiling_perforated_gypsum_board", "curtains_velvet", "curtains_densely_woven"), B, BH),
 "h1b": (m("audience_1_m2", "ceiling_perforated_gypsum_board", "curtains_velvet", "blinds_half_open"), B, BH),
 "h1c": (m("carpet_tufted_9.5mm", "hanging_absorber_panels_2", "curtains_velvet", "fibre_absorber_2"), B, BH),
 "h2a": (m("carpet_rubber_5mm", "curtains_cotton_0.33", "blinds_open", "chairs_unoccupied_plastic"), B, BH),
 "h2b": (m("carpet_thin", "curtains_cotton_0.33", "blinds_open", "blinds_open"), B, BH),
 "h2c": (m("felt_5mm", "curtains_glass_mat", "blinds_open", "curtains_cotton_0.33"), B, BH),
 "h3a": (m("carpet_tufted_9.5mm", "curtains_cotton_0.33", "blinds_open", "curtains_velvet"), S, SH),
 "h3b": (m("audience_floor", "curtains_glass_mat", "blinds_half_open", "curtains_cotton_0.33"), S, SH),
 "h3c": (m("carpet_1.35_kg_m2", "curtains_glass_mat", "blinds_open", "curtains_cotton_0.33"), S, SH),
 "h1d": (m("carpet_1.35_kg_m2", "ceiling_perforated_gypsum_board", "curtains_densely_woven", "fibre_absorber_2"), B, BH),
 "h1e": (m("audience_1_m2", "hanging_absorber_panels_2", "curtains_fabric", "curtains_densely_woven"), B, BH),
 "h1f": (m("carpet_tufted_9.5mm", "ceiling_fissured_tile", "curtains_0.2", "studio_curtains"), B, BH),
 "h1g": (m("carpet_tufted_9.5mm", "ceiling_perforated_gypsum_board", "fibre_absorber_2", "blinds_half_open"), B, BH),
 "h2d": (m("carpet_rubber_5mm", "curtains_cotton_0.33", "blinds_open", "blinds_open"), B, BH),
 "h2e": (m("carpet_soft_10mm", "curtains_cotton_0.33", "blinds_open", "chairs_wooden"), B, BH),
 "h2f": (m("carpet_rubber_5mm", "curtains_glass_mat", "blinds_open", "carpet_soft_10mm"), B, BH),
 "h2g": (m("carpet_soft_10mm", "carpet_rubber_5mm", "blinds_open", "curtains_cotton_0.33"), B, BH),
}
if __name__ == "__main__":
    out = json.load(open(RESULTS / 'room_hand.json')) if (RESULTS / 'room_hand.json').exists() else {}
    jobs = [(k, *v) for k, v in C.items() if k not in out]
    with mp.get_context("spawn").Pool(5) as p:
        for key, mats, size, head, mid, r in p.imap_unordered(job, jobs):
            o = r["rt60_by_octave_s"]
            hi = float(np.mean([o[f] for f in ("500", "1000", "2000", "4000")]))
            out[key] = dict(materials=mats, size=size, head=head, rt60_500_4k_s=hi, rt60_mid_s=mid,
                            rt60_broadband_s=r["rt60_s"], by_octave=o)
            print(key, round(hi, 3), [round(v, 2) for v in o.values()], flush=True)
    json.dump(out, open(RESULTS / "room_hand.json", "w"), indent=1)
