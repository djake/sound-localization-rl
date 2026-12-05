"""HO4 table checks (spec section 6), next to T4 and echo-free. ~20 s.

    .venv/bin/python spikes/oq22_ho4/analyze_ho4.py

  * AT6 ITD: share of cells whose median is within 1 sample (20.83 us) of the SAME cell's
    echo-free median (pass >= 95%), and cells whose median is on the wrong side of zero by more
    than 1 sample (pass: none). The 80 dead-ahead / dead-behind cells have no wrong side.
  * AT6 ILD (50 ms): share of off-axis cell medians on the correct side (pass >= 99%), and every
    failure within one turn of directly behind (171 / 189 deg).
  * ILD at 90 deg, the one-turn ILD from ahead, the mean / max absolute cell difference from
    echo-free, the dead-ahead offset and the burst scatter, at 5 and 50 ms (ILD window spike's
    definitions: median over headings of cell medians). AT4 does not apply (echo-free only).
Writes results/ho4_tables.json and fig_ho4_ild.png.
"""
import json

from common_o import *  # noqa: F401,F403

SAMPLE_US = 1e6 / FS
H = np.arange(N_DIR)[:, None]
REL = (np.arange(N_DIR)[None, :] - H) % N_DIR
LEFT = (REL >= 1) & (REL <= 19)
RIGHT = REL >= 21
OFF = LEFT | RIGHT


def rel_median(cellmed):
    return np.array([np.median(cellmed[REL == r]) for r in range(N_DIR)])


def at6_itd(itd, ef_itd):
    m, e = np.median(itd, -1), np.median(ef_itd, -1)
    dev = np.abs(m - e)
    wrong = (LEFT & (m < -SAMPLE_US)) | (RIGHT & (m > SAMPLE_US))
    return dict(cells_within_1_sample_pct=float(100 * np.mean(dev <= SAMPLE_US)), max_cell_dev_us=float(dev.max()),
                median_cell_dev_us=float(np.median(dev)), cells_wrong_side_gt_1_sample=int(wrong.sum()),
                readings_off_gt_100us_pct=float(100 * np.mean(np.abs(itd - e[..., None]) > 100)),
                passes=bool(np.mean(dev <= SAMPLE_US) >= 0.95 and wrong.sum() == 0))


def at6_ild(ild):
    m = np.median(ild, -1)
    ok = np.where(LEFT, m > 0, m < 0)[OFF]
    fails = {}
    for r in range(N_DIR):
        if r in (0, 20):
            continue
        sel = REL == r
        nf = int(((m[sel] <= 0) if r < 20 else (m[sel] >= 0)).sum())
        if nf:
            fails[f"{9 * r}"] = nf
    only_near_behind = all(int(k) in (171, 189) for k in fails)
    wrong_read = ((ild <= 0) & LEFT[..., None]).sum() + ((ild >= 0) & RIGHT[..., None]).sum()
    return dict(cells_correct_side_pct=float(100 * ok.mean()), failing_dirs_deg_cells=fails,
                failures_only_within_one_turn_of_behind=bool(only_near_behind),
                wrong_side_readings_pct=float(100 * wrong_read / (OFF.sum() * ild.shape[-1])),
                passes=bool(ok.mean() >= 0.99 and only_near_behind))


def ild_shape(ild, ef):
    m, e = np.median(ild, -1), np.median(ef, -1)
    rel = rel_median(m)
    d = m - e
    ahead = m[REL == 0]
    return dict(ild_at90_db=float(rel[10]), ild_at270_db=float(rel[30]),
                one_turn_from_ahead_db=float(0.5 * (rel[1] - rel[39])),
                one_turn_from_behind_db=float(0.5 * (rel[19] - rel[21])),
                mean_abs_cell_diff_vs_echo_free_db=float(np.abs(d).mean()),
                max_abs_cell_diff_vs_echo_free_db=float(np.abs(d).max()),
                ahead_offset_median_abs_db=float(np.median(np.abs(ahead))), ahead_offset_max_abs_db=float(np.abs(ahead).max()),
                scatter_sd_db_median=float(np.median(ild.std(-1, ddof=1))),
                ild_by_rel_db=[round(float(x), 2) for x in rel])


def main():
    choice = json.load(open(RESULTS / "ho4_choice.json"))
    rooms_json = json.load(open(PILOT / "results" / "rooms.json"))
    build = json.load(open(RESULTS / "build_ho4.json"))
    out = dict(materials=choice["materials"], rt60_500_4k_s=dict(HO4=choice["rt60_500_4k_s"],
               **{n: rooms_json[n]["rt60_500_4k_s"] for n in ["T1", "T2", "T3", "T4", "H1", "H2", "H3"]}),
               rt60_by_octave_s=dict(HO4=choice["rt60_by_octave_s"], T4=rooms_json["T4"]["rt60_by_octave_s"]),
               min_wall_clearance_m=build["min_wall_clearance_m"], max_image_order_kept=build["max_image_order_kept"],
               build_cpu_min=build["cpu_total_s"] / 60, rooms={})
    ef_itd = load_itd(ECHO_FREE)
    for n in [ECHO_FREE, "T4", "HO4"]:
        itd = load_itd(n)
        r = dict(itd_scatter_sd_us_median=float(np.median(itd.std(-1))))
        if n != ECHO_FREE:
            r["AT6_itd"] = at6_itd(itd, ef_itd)
        for w in ("w5", "w50"):
            ild = load_ild(n, w)
            r[w] = dict(shape=ild_shape(ild, load_ild(ECHO_FREE, w)), AT6_ild=at6_ild(ild))
        out["rooms"][n] = r
        print(n, r.get("AT6_itd"), {w: (round(r[w]["shape"]["ild_at90_db"], 2), round(r[w]["shape"]["one_turn_from_ahead_db"], 2),
                                        round(r[w]["shape"]["mean_abs_cell_diff_vs_echo_free_db"], 2),
                                        r[w]["AT6_ild"]["cells_correct_side_pct"], r[w]["AT6_ild"]["failing_dirs_deg_cells"])
                                    for w in ("w5", "w50")}, flush=True)
    # HO4's own 100 ms window is exact (110 ms stored); 20 / 100 ms reported for the record
    d = np.load(ho4_path())
    ef20, ef100 = win_ild(ECHO_FREE, "w20"), win_ild(ECHO_FREE, "w100")
    out["rooms"]["HO4"]["w20"] = dict(shape=ild_shape(d["ild_w20"], ef20), AT6_ild=at6_ild(d["ild_w20"]))
    out["rooms"]["HO4"]["w100"] = dict(shape=ild_shape(d["ild_w100"], ef100), AT6_ild=at6_ild(d["ild_w100"]))
    # where does HO4 sit among the ILD window spike's rooms? (50 ms, mean abs cell difference)
    ws = json.load(open(WIN_SPIKE / "results" / "windows_summary.json"))["windows"]["w50"]["rooms"]
    out["w50_mean_abs_diff_all_rooms_db"] = {k: v["diff_vs_echo_free_db"]["mean_abs"] for k, v in ws.items()} | \
        {"HO4": out["rooms"]["HO4"]["w50"]["shape"]["mean_abs_cell_diff_vs_echo_free_db"]}
    out["w50_ild_at90_all_rooms_db"] = {k: v["ild_at90_db"] for k, v in ws.items()} | \
        {"HO4": out["rooms"]["HO4"]["w50"]["shape"]["ild_at90_db"]}
    json.dump(out, open(RESULTS / "ho4_tables.json", "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ang = np.arange(N_DIR + 1) * 9 - 180
    order = [(r + 20) % 40 for r in range(N_DIR + 1)]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for n, col in ((ECHO_FREE, "black"), ("T4", "#d62728"), ("HO4", "#1f5fa8")):
        ax.plot(ang, np.array(out["rooms"][n]["w50"]["shape"]["ild_by_rel_db"])[order], color=col, lw=1.6,
                label=f"{n}, 50 ms")
        ax.plot(ang, np.array(out["rooms"][n]["w5"]["shape"]["ild_by_rel_db"])[order], ":", color=col, lw=1,
                label=f"{n}, 5 ms")
    ax.axhspan(-1, 1, color="grey", alpha=0.15, label="50 ms centre bin ±1 dB")
    ax.set_xticks(range(-180, 181, 45))
    ax.set_xlabel("source direction relative to the nose (deg, + = left)")
    ax.set_ylabel("ILD (dB), median over headings")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig_ho4_ild.png", dpi=120)


if __name__ == "__main__":
    main()
