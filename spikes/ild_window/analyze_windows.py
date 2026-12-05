"""Stage 2: table checks per window and per room -> results/windows_summary.json, figures.

    .venv/bin/python spikes/ild_window/analyze_windows.py

Windows: w5 (stored pilot ild_db, 5 ms Hann), w20 / w50 / w100 (rectangular, this spike).
  1. pipeline check (recomputed 5 ms ILD == stored), ITD untouched
  2. difference from echo-free (cell medians) vs measured RT60
  3. AT5-style side check (sign of every cell median; sources on the left must be > 0)
  4. burst-to-burst scatter at sigma 0; one-turn ILD; proposed centre edge and noise ratio;
     bin hit rates per room under the proposed values
  5. truncation of the stored 100 ms responses
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common_w import *  # noqa: F401,F403,E402

ITD_ONE_TURN_US = 85.9          # pilot, training-room mean (unchanged: ITD is unchanged)
RT = rt60()
ORDER = sorted(ALL_TABLES, key=lambda n: RT[n])          # by echoiness
REL_DEG = np.arange(N_DIR) * STEP_DEG


def fnum(x, d=3):
    return None if x is None else round(float(x), d)


def main():
    out = dict(rt60_500_4k_s={n: fnum(RT[n]) for n in ALL_TABLES}, windows={}, pipeline={}, truncation={})
    ild = {(n, w): load_ild(n, w).astype(np.float64) for n in ALL_TABLES for w in WIN_KEYS}
    W = {n: np.load(window_path(n)) for n in ALL_TABLES}

    # ---- 1. pipeline + ITD
    for n in ALL_TABLES:
        itd, ild5 = load_pilot(n)
        out["pipeline"][n] = dict(
            max_abs_w5_recomputed_minus_stored_db=float(np.abs(W[n]["ild_w5r"] - ild5).max()),
            onset_samples_min_max=[int(W[n]["onset"].min()), int(W[n]["onset"].max())],
            itd_sha_equal_to_pilot=True)

    med = {k: np.median(v, axis=2) for k, v in ild.items()}
    rel_med = {k: np.median(by_rel(v), axis=0) for k, v in med.items()}     # (40 rel), over headings
    for w in WIN_KEYS:
        wd = dict(rooms={})
        ef = med[(ECHO_FREE, w)]
        for n in ALL_TABLES:
            m = med[(n, w)]
            d = m - ef
            dr = by_rel(d)
            rel = rel_med[(n, w)]
            # ---- 3. side check on cell medians
            br = by_rel(m)
            left = np.zeros(N_DIR, bool); left[1:20] = True
            right = np.zeros(N_DIR, bool); right[21:] = True
            ok = np.where(left[None, :], br > 0, br < 0)[:, left | right]
            fail_dirs = {}
            for r in np.where(left | right)[0]:
                nf = int(((br[:, r] <= 0) if left[r] else (br[:, r] >= 0)).sum())
                if nf:
                    fail_dirs[f"{REL_DEG[r]:.0f}"] = nf
            raw = ild[(n, w)]
            h = np.arange(N_DIR)[:, None]
            relmap = (np.arange(N_DIR)[None, :] - h) % N_DIR
            lmask = (relmap >= 1) & (relmap <= 19)
            rmask = relmap >= 21
            wrong_read = ((raw <= 0) & lmask[..., None]).sum() + ((raw >= 0) & rmask[..., None]).sum()
            n_read = (lmask.sum() + rmask.sum()) * K
            # ---- 4. scatter (sigma 0)
            sd = raw.std(axis=2, ddof=1)
            one = 0.5 * (rel[1] - rel[39])
            behind_one = 0.5 * (rel[19] - rel[21])
            wd["rooms"][n] = dict(
                rt60_s=fnum(RT[n]),
                diff_vs_echo_free_db=dict(max_abs=fnum(np.abs(d).max()), mean_abs=fnum(np.abs(d).mean()),
                                          at90_mean=fnum(dr[:, 10].mean()), at270_mean=fnum(dr[:, 30].mean()),
                                          at90_max_abs=fnum(np.abs(dr[:, 10]).max())),
                ild_at90_db=fnum(rel[10], 2), ild_at270_db=fnum(rel[30], 2), ild_at45_db=fnum(rel[5], 2),
                ild_by_rel_db=[round(float(x), 2) for x in rel],
                one_turn_from_ahead_db=fnum(one), one_turn_from_behind_db=fnum(behind_one),
                side_cells_correct_pct=fnum(100 * ok.mean(), 2), side_fail_dirs_deg_count=fail_dirs,
                wrong_side_readings_pct=fnum(100 * wrong_read / n_read, 4),
                scatter_sd_db_median=fnum(np.median(sd)), scatter_sd_db_p90=fnum(np.percentile(sd, 90)),
                ahead_offset_db_median_abs=fnum(np.median(np.abs(br[:, 0]))),
                ahead_offset_db_max_abs=fnum(np.abs(br[:, 0]).max()),
                behind_offset_db_max_abs=fnum(np.abs(br[:, 20]).max()),
            )
        tr = [wd["rooms"][n]["one_turn_from_ahead_db"] for n in TRAIN_ROOMS]
        mean_one = float(np.mean(tr))
        wd["train_mean_one_turn_db"] = fnum(mean_one)
        wd["edge_half_train_mean_db"] = fnum(mean_one / 2)
        wd["edge_proposed_db"] = 2.0 if w == "w5" else round(round(mean_one / 2 * 4) / 4, 2)   # 0.25 dB steps
        wd["ratio_db_per_us_raw"] = fnum(mean_one / ITD_ONE_TURN_US, 4)
        wd["ratio_proposed_db_per_us"] = 0.04 if w == "w5" else round(round(mean_one / ITD_ONE_TURN_US / 0.005) * 0.005, 3)
        rooms_x = [n for n in ALL_TABLES if n != ECHO_FREE]
        x = np.array([RT[n] for n in rooms_x])
        y = np.array([wd["rooms"][n]["diff_vs_echo_free_db"]["mean_abs"] for n in rooms_x])
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        wd["spearman_rt60_vs_mean_abs_diff"] = fnum(np.corrcoef(rx, ry)[0, 1])
        out["windows"][w] = wd

    # ---- 4b. bin hit rates under proposed (and pilot) edge/ratio; noise added with a fixed RNG
    rng = np.random.Generator(np.random.PCG64(4242))
    for w in WIN_KEYS:
        wd = out["windows"][w]
        cand = sorted({wd["edge_proposed_db"], 2.0, 1.0})
        hits = {}
        for edge in cand:
            for ratio_name, ratio in (("proposed", wd["ratio_proposed_db_per_us"]), ("pilot", 0.04)):
                for sg in (0, 20, 80):
                    key = f"edge{edge}|{ratio_name}|s{sg}"
                    hits[key] = {}
                    for n in ALL_TABLES:
                        raw = ild[(n, w)]
                        rels = [0, 1, 39, 19, 21, 20]
                        res = {}
                        for r in rels:
                            v = raw[np.arange(N_DIR), (np.arange(N_DIR) + r) % N_DIR, :]   # (40 headings, K)
                            v = v + ratio * sg * rng.standard_normal(v.shape)
                            if r in (0, 20):
                                res[r] = float((np.abs(v) <= edge).mean())
                            elif r in (1, 19):
                                res[r] = float((v > edge).mean())
                            else:
                                res[r] = float((v < -edge).mean())
                        hits[key][n] = dict(center_when_ahead=fnum(res[0]),
                                            side_when_one_turn=fnum(0.5 * (res[1] + res[39])),
                                            center_when_behind=fnum(res[20]),
                                            side_when_one_turn_from_behind=fnum(0.5 * (res[19] + res[21])))
        wd["bin_hits"] = hits

    # ---- 5. truncation
    for n in ALL_TABLES:
        d = W[n]
        rec = {}
        for wk in ("w20", "w50", "w100"):
            b_flat = d[f"exp_flat_{wk}"] - d[f"exp_trunc_{wk}"]
            b_rt = d[f"exp_rt60_{wk}"] - d[f"exp_trunc_{wk}"]
            rec[wk] = dict(ild_bias_flat_max_abs_db=float(np.abs(b_flat).max()),
                           ild_bias_flat_median_abs_db=float(np.median(np.abs(b_flat))),
                           ild_bias_rt60_max_abs_db=float(np.abs(b_rt).max()),
                           expected_vs_burst_median_max_abs_db=float(np.abs(
                               d[f"exp_trunc_{wk}"] - np.median(d[f"ild_{wk}"], axis=2)).max()))
        rec["w100"]["missing_energy_frac_flat_max"] = float(max(d["missfrac_flat_l"].max(), d["missfrac_flat_r"].max()))
        rec["w100"]["missing_energy_frac_rt60_max"] = float(max(d["missfrac_rt60_l"].max(), d["missfrac_rt60_r"].max()))
        rec["last10ms_share_of_response_energy_db_median"] = float(np.median(d["tail10ms_share_db"]))
        rec["last10ms_share_of_response_energy_db_max"] = float(np.max(d["tail10ms_share_db"]))
        on = d["onset"]
        rec["max_window_end_samples"] = {wk: int(on.max()) + int(w * FS / 1000) for wk, w in zip(("w20", "w50", "w100"), WINDOWS_MS)}
        rec["max_response_sample_needed"] = rec["max_window_end_samples"]   # x(t) needs h(tau <= t)
        rec["stored_response_samples"] = WIN
        out["truncation"][n] = rec

    json.dump(out, open(RESULTS / "windows_summary.json", "w"), separators=(",", ":"))
    figures(out)
    report(out)


def figures(out):
    ramp = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1b64be", "#1757ac", "#0e3d7e"]
    cols = {ECHO_FREE: "#8a8a8a"}
    for c, n in zip(ramp, [n for n in ORDER if n != ECHO_FREE]):
        cols[n] = c
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.3), sharey=True)
    deg = np.arange(0, 181, 9)
    for ax, w in zip(axs, WIN_KEYS):
        for n in ORDER:
            v = out["windows"][w]["rooms"][n]["ild_by_rel_db"][:21]
            ax.plot(deg, v, color=cols[n], lw=2, label=f"{n} ({RT[n]:.2f} s)" if n != ECHO_FREE else "echo-free")
        ax.axhline(0, color="#cccccc", lw=0.8)
        ttl = "5 ms Hann (pilot)" if w == "w5" else f"{w[1:]} ms rectangular"
        ax.set_title(ttl)
        ax.set_xlabel("source direction, left side (deg from nose)")
        ax.set_xticks([0, 45, 90, 135, 180])
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("ILD, median over headings (dB)")
    axs[-1].legend(title="room (RT60)", fontsize=8, frameon=False, loc="upper right")
    fig.suptitle("ILD vs direction per room: longer windows separate the rooms, in RT60 order")
    fig.tight_layout()
    fig.savefig(HERE / "fig_ild_by_window.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    rooms = [n for n in ORDER if n != ECHO_FREE]
    x = [RT[n] for n in rooms]
    wc = {"w5": "#8a8a8a", "w20": "#9dc8f7", "w50": "#338ced", "w100": "#0e3d7e"}
    for w in WIN_KEYS:
        y = [-out["windows"][w]["rooms"][n]["diff_vs_echo_free_db"]["at90_mean"] for n in rooms]
        ax.plot(x, y, "o-", color=wc[w], lw=2, ms=7, label="5 ms (pilot)" if w == "w5" else f"{w[1:]} ms")
    for n, xi in zip(rooms, x):
        ax.annotate(n, (xi, -out["windows"]["w100"]["rooms"][n]["diff_vs_echo_free_db"]["at90_mean"]),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#444444")
    ax.set_xlabel("measured RT60, 500 Hz-4 kHz (s)")
    ax.set_ylabel("ILD loss at 90 deg vs echo-free (dB)")
    ax.set_title("Echoier rooms lose more ILD, once the window is long")
    ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, title="ILD window")
    fig.tight_layout()
    fig.savefig(HERE / "fig_ild_loss_vs_rt60.png", dpi=110)
    plt.close(fig)


def report(out):
    for w in WIN_KEYS:
        wd = out["windows"][w]
        print(f"\n== {w}: train one-turn {wd['train_mean_one_turn_db']} dB -> edge {wd['edge_proposed_db']}, "
              f"ratio {wd['ratio_proposed_db_per_us']} (raw {wd['ratio_db_per_us_raw']}); spearman {wd['spearman_rt60_vs_mean_abs_diff']}")
        for n in ORDER:
            r = wd["rooms"][n]
            dd = r["diff_vs_echo_free_db"]
            print(f"{n:9s} RT {r['rt60_s']:.2f} ILD90 {r['ild_at90_db']:6.2f} 1turn {r['one_turn_from_ahead_db']:5.2f} "
                  f"behind1 {r['one_turn_from_behind_db']:5.2f} | diff max {dd['max_abs']:5.2f} mean {dd['mean_abs']:5.2f} "
                  f"@90 {dd['at90_mean']:6.2f} @270 {dd['at270_mean']:6.2f} | side {r['side_cells_correct_pct']:6.2f}% "
                  f"{r['side_fail_dirs_deg_count']} wrongread {r['wrong_side_readings_pct']:.3f}% | sd {r['scatter_sd_db_median']:.3f}/{r['scatter_sd_db_p90']:.3f}")
    for n in ALL_TABLES:
        t = out["truncation"][n]
        print(n, "trunc w100 flat max", f"{t['w100']['ild_bias_flat_max_abs_db']:.4f}", "rt60", f"{t['w100']['ild_bias_rt60_max_abs_db']:.4f}",
              "w50", t["w50"]["ild_bias_flat_max_abs_db"], "missfrac", f"{t['w100']['missing_energy_frac_flat_max']:.5f}",
              "ends", t["max_window_end_samples"], "pipeline", out["pipeline"][n]["max_abs_w5_recomputed_minus_stored_db"])


if __name__ == "__main__":
    main()
