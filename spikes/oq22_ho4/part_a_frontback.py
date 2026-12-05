"""Part A (OQ22): does one reading still leave front/back unresolved with the 50 ms ILD window?
~1-2 min, one process.

    .venv/bin/python spikes/oq22_ho4/part_a_frontback.py

Classifier (the pilot's, spikes/head_ild_pilot/analyze_tables.py, imported unchanged):
  * one mirror pair at a time: phi against 180 deg - phi (19 pairs: 0/180 and 9..81 deg on each
    side; 90/270 are their own mirror and are skipped);
  * readings pooled over all 40 headings (an agent does not know its heading);
  * train on the first 100 bursts of every cell, test on the other 100;
  * continuous: nearest class mean, each feature scaled by its pooled within-class SD
    (fb_accuracy); binned: (5 ITD bins x 3 ILD bins) of one reading, each bin code assigned
    to the class that has more training readings in it (the pilot's fb_binned, here with
    per-pair output). ITD bins +/-40, +/-260 us. ILD edge +/-1.0 dB at 50 ms, +/-2.0 dB at 5 ms.
  * noise: sigma_ITD in {0, 20, 40, 80} us, sigma_ILD = 0.025 dB/us x sigma_ITD at 50 ms
    (0.04 at 5 ms), added independently to every training and test reading.
ITD is the pilot's stored itd_us; 5 ms ILD the stored ild_db; 50 ms ILD the ILD window
spike's ild_w50 (same bursts). Rooms: echo-free, T1..T4 each, T1-T4 pooled (each relative
direction's readings from the four rooms concatenated, halves kept apart), and HO4 if built.
Writes results/oq22_summary.json, results/oq22_tables.md, fig_oq22_by_pair.png.
"""
import json
import time

from common_o import *  # noqa: F401,F403
from analyze_tables import PAIRS, REL, bin_ild, bin_itd, fb_accuracy   # pilot, read-only

SIGMAS = [0, 20, 40, 80]
WINDOWS = ["w5", "w50"]
FEATS = ["itd", "ild", "itd+ild"]
PAIR_LABELS = [f"{9*i}/{9*j}" for i, j in PAIRS]
PASS_LIMIT = 0.90


def halves(itd, ild):
    """(40 rel, 2 halves, 40*K/2, 2 features) readings pooled over headings."""
    out = np.zeros((N_DIR, 2, N_DIR * K // 2, 2))
    for r in range(N_DIR):
        ci, cl = itd[REL == r], ild[REL == r]          # (40 cells, K)
        out[r, 0, :, 0], out[r, 1, :, 0] = ci[:, :K // 2].ravel(), ci[:, K // 2:].ravel()
        out[r, 0, :, 1], out[r, 1, :, 1] = cl[:, :K // 2].ravel(), cl[:, K // 2:].ravel()
    return out


def binned_pair(a_tr, b_tr, a_te, b_te, sig_i, sig_l, edge, use_ild, rng):
    def code(x):
        bi = bin_itd(x[:, 0] + rng.standard_normal(len(x)) * sig_i)
        bl = bin_ild(x[:, 1] + rng.standard_normal(len(x)) * sig_l, edge)
        return bi * 3 + bl if use_ild else bi
    ca_tr, cb_tr, ca_te, cb_te = code(a_tr), code(b_tr), code(a_te), code(b_te)
    ha, hb = np.bincount(ca_tr, minlength=15), np.bincount(cb_tr, minlength=15)
    pred_a, tie = ha > hb, ha == hb
    ok = (np.sum(pred_a[ca_te] & ~tie[ca_te]) + 0.5 * np.sum(tie[ca_te])
          + np.sum(~pred_a[cb_te] & ~tie[cb_te]) + 0.5 * np.sum(tie[cb_te]))
    return ok / (len(ca_te) + len(cb_te))


def summarize(accs):
    accs = np.asarray(accs)
    return dict(mean_all19=float(accs.mean()), mean_excl_0_180=float(accs[1:].mean()),
                pair_0_180=float(accs[0]), share_pairs_ge_90=float(np.mean(accs >= 0.9)),
                by_pair={lab: round(float(a), 4) for lab, a in zip(PAIR_LABELS, accs)})


def run_room(data, w, seed):
    edge, ratio = SETTINGS[w]
    out = {}
    for sg in SIGMAS:
        sig = np.array([sg, ratio * sg])
        rng = np.random.Generator(np.random.PCG64(seed * 1000 + sg))
        res = {}
        for f, cols in (("itd", [0]), ("ild", [1]), ("itd+ild", [0, 1])):
            accs = [fb_accuracy(data[i, 0][:, cols], data[j, 0][:, cols], data[i, 1][:, cols], data[j, 1][:, cols],
                                sig[cols], rng) for i, j in PAIRS]
            res[f"continuous_{f}"] = summarize(accs)
        for lab, use_ild in (("binned_itd+ild", True), ("binned_itd", False)):
            accs = [binned_pair(data[i, 0], data[j, 0], data[i, 1], data[j, 1], sig[0], sig[1], edge, use_ild, rng)
                    for i, j in PAIRS]
            res[lab] = summarize(accs)
        out[f"s{sg}"] = res
    return out


def main():
    t0 = time.process_time()
    rooms = [ECHO_FREE] + TRAIN_ROOMS
    if ho4_path().exists():
        rooms.append("HO4")
    data = {}
    for n in rooms:
        itd = load_itd(n).astype(np.float64)
        for w in WINDOWS:
            data[(n, w)] = halves(itd, load_ild(n, w).astype(np.float64))
    for w in WINDOWS:
        data[("T1-T4", w)] = np.concatenate([data[(n, w)] for n in TRAIN_ROOMS], axis=2)
    names = ["T1-T4"] + rooms
    res = dict(settings={w: dict(ild_edge_db=SETTINGS[w][0], ratio_db_per_us=SETTINGS[w][1]) for w in WINDOWS},
               sigmas_itd_us=SIGMAS, pairs=PAIR_LABELS, pass_limit=PASS_LIMIT, rooms={})
    for si, n in enumerate(names):
        res["rooms"][n] = {w: run_room(data[(n, w)], w, seed=100 * si + (5 if w == "w5" else 50)) for w in WINDOWS}
        b = res["rooms"][n]
        print(n, " | ".join(f"{w}: cont {b[w]['s20']['continuous_itd+ild']['mean_all19']:.3f} "
                            f"bin {b[w]['s20']['binned_itd+ild']['mean_all19']:.3f}" for w in WINDOWS), flush=True)
    head = res["rooms"]["T1-T4"]["w50"]["s20"]["continuous_itd+ild"]
    res["verdict"] = dict(
        criterion="continuous ITD + ILD at base noise (sigma_ITD 20 us), mean over all 19 pairs, < 90%",
        value_T1_T4_w50=head["mean_all19"], passes=bool(head["mean_all19"] < PASS_LIMIT),
        per_room_w50={n: res["rooms"][n]["w50"]["s20"]["continuous_itd+ild"]["mean_all19"] for n in names},
        pair_0_180_w50={n: res["rooms"][n]["w50"]["s20"]["continuous_itd+ild"]["pair_0_180"] for n in names})
    res["cpu_s"] = time.process_time() - t0
    json.dump(res, open(RESULTS / "oq22_summary.json", "w"), indent=1)
    write_tables(res, names)
    figure(res)
    print("verdict", res["verdict"], f"cpu {res['cpu_s']:.0f}s")


def pct(x):
    return f"{100 * x:.1f}"


def write_tables(res, names):
    L = ["# OQ22 tables (generated by part_a_frontback.py)", ""]
    L += ["## Mean accuracy over all 19 pairs / excluding 0-180 (continuous ITD + ILD and binned)", "",
          "| Room | Window | " + " | ".join(f"cont. σ{s}" for s in SIGMAS) + " | " +
          " | ".join(f"binned σ{s}" for s in SIGMAS) + " |", "|---|---|" + "---|" * (2 * len(SIGMAS))]
    for n in names:
        for w in WINDOWS:
            r = res["rooms"][n][w]
            c = [f"{pct(r[f's{s}']['continuous_itd+ild']['mean_all19'])} / {pct(r[f's{s}']['continuous_itd+ild']['mean_excl_0_180'])}" for s in SIGMAS]
            b = [f"{pct(r[f's{s}']['binned_itd+ild']['mean_all19'])} / {pct(r[f's{s}']['binned_itd+ild']['mean_excl_0_180'])}" for s in SIGMAS]
            L.append(f"| {n} | {w} | " + " | ".join(c + b) + " |")
    L += ["", "## Single cues at base noise (σ_ITD 20), mean over 19 pairs", "",
          "| Room | Window | ITD only | ILD only | ITD + ILD | binned ITD only | binned ITD + ILD |", "|---|---|---|---|---|---|---|"]
    for n in names:
        for w in WINDOWS:
            r = res["rooms"][n][w]["s20"]
            L.append(f"| {n} | {w} | " + " | ".join(pct(r[k]["mean_all19"]) for k in (
                "continuous_itd", "continuous_ild", "continuous_itd+ild", "binned_itd", "binned_itd+ild")) + " |")
    for kind in ("continuous_itd+ild", "binned_itd+ild"):
        L += ["", f"## Per pair, {kind}, T1-T4 pooled (5 ms → 50 ms)", "",
              "| Pair | " + " | ".join(f"σ{s}" for s in SIGMAS) + " |", "|---|" + "---|" * len(SIGMAS)]
        for lab in PAIR_LABELS:
            cells = [f"{pct(res['rooms']['T1-T4']['w5'][f's{s}'][kind]['by_pair'][lab])} → "
                     f"{pct(res['rooms']['T1-T4']['w50'][f's{s}'][kind]['by_pair'][lab])}" for s in SIGMAS]
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L += ["", "## Per pair at base noise, continuous ITD + ILD, 50 ms, every room", "",
          "| Pair | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for lab in PAIR_LABELS:
        L.append(f"| {lab} | " + " | ".join(pct(res["rooms"][n]["w50"]["s20"]["continuous_itd+ild"]["by_pair"][lab])
                                            for n in names) + " |")
    open(RESULTS / "oq22_tables.md", "w").write("\n".join(L) + "\n")


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    phis = list(range(0, 82, 9))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, kind, title in ((axes[0], "continuous_itd+ild", "One continuous ITD + ILD reading"),
                            (axes[1], "binned_itd+ild", "One binned reading (5 ITD × 3 ILD bins)")):
        for w, col in (("w5", "#888888"), ("w50", "#1f5fa8")):
            for sg, ls in ((0, ":"), (20, "-"), (80, "--")):
                bp = res["rooms"]["T1-T4"][w][f"s{sg}"][kind]["by_pair"]
                ys = []
                for p in phis:     # average the left (p/180-p) and right (360-p/180+p) pairs
                    labs = [f"{p}/{180-p}"] if p == 0 else [f"{p}/{180-p}", f"{180+p}/{360-p}"]
                    ys.append(100 * np.mean([bp[x] for x in labs]))
                ax.plot(phis, ys, ls, color=col, marker="o", ms=3,
                        label=f"{'5' if w == 'w5' else '50'} ms ILD, σ_ITD {sg} µs")
        ax.axhline(50, color="k", lw=0.5)
        ax.axhline(90, color="r", lw=0.5, ls=":")
        ax.set_xticks(phis)
        ax.set_xticklabels([f"{p}°/{180-p}°" for p in phis], rotation=45, fontsize=7)
        ax.set_xlabel("mirror pair (angle from the nose / from behind)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("front/back accuracy (%), T1–T4 pooled")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "fig_oq22_by_pair.png", dpi=120)


if __name__ == "__main__":
    main()
