"""Parts 1-4: acceptance checks, what ILD looks like, the front/back check (b), bins and the
noise scale. Needs the tables from build_tables.py. ~2-4 min.

    .venv/bin/python spikes/head_ild_pilot/analyze_tables.py

Writes results/tables_summary.json and fig_ild_vs_direction.png.

Conventions: rel = (source - heading) mod 40, 0 straight ahead, 20 directly behind, 1..19 on
the LEFT (ITD > 0, ILD > 0 expected). "Cell" = one (heading, source). Cell value = median
of its K = 200 readings.
"""
import json

from common import *  # noqa: F401,F403

ILD_TOL_DB = 1.0               # chosen ILD analogue of AT6's 1-sample ITD tolerance
SIGMA_BASE_US = 20.0
DRAFT_RATIO = 1.0 / 20.0       # draft (e): 1 dB at sigma_ITD = 20 us

H = np.arange(N_DIR)[:, None]
S = np.arange(N_DIR)[None, :]
REL = (S - H) % N_DIR          # (40, 40)
SIGNED = np.where(REL > 20, REL - 40, REL)


def by_rel(cellvals):
    """(40,40[,...]) cell array -> list over rel of arrays of the 40 cells with that rel."""
    return [cellvals[REL == r] for r in range(N_DIR)]


def readings_by_rel(tab):
    """(40,40,K) -> (40 rel, 40*K) readings pooled over headings."""
    out = np.zeros((N_DIR, N_DIR * tab.shape[-1]), dtype=np.float64)
    for r in range(N_DIR):
        out[r] = tab[REL == r].ravel()
    return out


# ------------------------------------------------------------------ AT4 / AT5 / AT6
def at4(itd, ild):
    """Spec AT4 uses cell MEANS. Each cell here has its own 200 random bursts and the 5 ms
    estimator has rare outlier readings, so means also report per-cell sampling noise.
    Medians, and means after dropping readings > 100 us from the cell median, are also given."""
    mi, ml = itd.mean(-1), ild.mean(-1)
    di = max(float(np.ptp(v)) for v in by_rel(mi))
    dl = max(float(np.ptp(v)) for v in by_rel(ml))
    med_i, med_l = np.median(itd, -1), np.median(ild, -1)
    dmi = max(float(np.ptp(v)) for v in by_rel(med_i))
    dml = max(float(np.ptp(v)) for v in by_rel(med_l))
    out_mask = np.abs(itd - med_i[..., None]) > 100
    trimmed = np.where(out_mask, np.nan, itd)
    dti = max(float(np.ptp(v)) for v in by_rel(np.nanmean(trimmed, -1)))
    return dict(itd_max_disagreement_us=di, ild_max_disagreement_db=dl, itd_pass_2us=di <= 2.0,
                itd_max_disagreement_medians_us=dmi, ild_max_disagreement_medians_db=dml,
                itd_max_disagreement_trimmed_means_us=dti,
                itd_outlier_readings_gt_100us=float(out_mask.mean()))


def at5(ef_itd_rel, ef_ild_rel):
    """Echo-free table vs raw KEMAR responses at the nearest measured direction, same estimator."""
    hrtf = load_hrtf()
    az, col = np.asarray(hrtf.source_locs[0]), np.asarray(hrtf.source_locs[1])
    cart = np.stack([np.sin(col) * np.cos(az), np.sin(col) * np.sin(az), np.cos(col)], axis=1)
    raw_i, raw_l = np.zeros(N_DIR), np.zeros(N_DIR)
    for r in range(N_DIR):
        a = np.deg2rad(AZ[r])
        i = int(np.argmax(cart @ np.array([np.cos(a), np.sin(a), 0.0])))
        rng = cell_rng(99, 0, r)
        vals = []
        for _ in range(40):
            b = rng.standard_normal(BURST)
            x_l = np.pad(fftconvolve(b, hrtf.impulse_responses[i, 0]), (0, WIN))[:WIN]
            x_r = np.pad(fftconvolve(b, hrtf.impulse_responses[i, 1]), (0, WIN))[:WIN]
            vals.append(estimate(x_l, x_r)[:2])
        vals = np.array(vals)
        raw_i[r], raw_l[r] = np.median(vals[:, 0]), np.median(vals[:, 1])
    di, dl = np.abs(ef_itd_rel - raw_i), np.abs(ef_ild_rel - raw_l)
    return dict(itd_largest_us=float(di.max()), itd_median_us=float(np.median(di)),
                itd_pass_1_sample=bool(di.max() <= SAMPLE_US),
                ild_largest_db=float(dl.max()), ild_median_db=float(np.median(dl)),
                raw_itd_us=raw_i.round(1).tolist(), raw_ild_db=raw_l.round(2).tolist())


def at6(med_itd, med_ild, ef_itd_rel, ef_ild_rel, itd, ild):
    ref_i, ref_l = ef_itd_rel[REL], ef_ild_rel[REL]
    di, dl = med_itd - ref_i, med_ild - ref_l
    side_i = np.abs(ref_i) > SAMPLE_US
    wrong_i = side_i & (np.sign(med_itd) != np.sign(ref_i)) & (np.abs(med_itd) > SAMPLE_US)
    side_l = np.abs(ref_l) > ILD_TOL_DB
    wrong_l = side_l & (np.sign(med_ild) != np.sign(ref_l)) & (np.abs(med_ild) > ILD_TOL_DB)
    rdi = itd - ref_i[..., None]
    rdl = ild - ref_l[..., None]
    return dict(
        itd_cells_within_1_sample=float(np.mean(np.abs(di) <= SAMPLE_US)),
        itd_cells_wrong_side=int(wrong_i.sum()),
        itd_largest_cell_dev_us=float(np.abs(di).max()),
        itd_readings_off_gt_1_sample=float(np.mean(np.abs(rdi) > SAMPLE_US)),
        itd_readings_off_gt_100us=float(np.mean(np.abs(rdi) > 100)),
        itd_pass=bool(np.mean(np.abs(di) <= SAMPLE_US) >= 0.95 and wrong_i.sum() == 0),
        ild_cells_within_1db=float(np.mean(np.abs(dl) <= 1.0)),
        ild_cells_within_2db=float(np.mean(np.abs(dl) <= 2.0)),
        ild_cells_wrong_side=int(wrong_l.sum()),
        ild_median_cell_dev_db=float(np.median(dl)),
        ild_median_abs_cell_dev_db=float(np.median(np.abs(dl))),
        ild_readings_off_gt_1db=float(np.mean(np.abs(rdl) > 1.0)),
        ild_readings_off_gt_3db=float(np.mean(np.abs(rdl) > 3.0)),
    )


# ------------------------------------------------------------------ ILD shape
def ild_shape(med_ild, ild, ef_ild_rel):
    rel_mean = np.array([v.mean() for v in by_rel(med_ild)])
    rel_min = np.array([v.min() for v in by_rel(med_ild)])
    rel_max = np.array([v.max() for v in by_rel(med_ild)])
    scatter = np.median(ild.std(-1))
    side = (SIGNED != 0) & (np.abs(SIGNED) != 20)
    sgn = np.sign(SIGNED)
    cell_ok = np.sign(med_ild) == sgn
    read_ok = np.sign(ild) == sgn[..., None]
    fail_rel = sorted({int(r) for r in REL[side & ~cell_ok]})
    big = np.abs(ef_ild_rel) > 1.0
    shrink = float(np.median(rel_mean[big] / ef_ild_rel[big]))
    per_rel_read_ok = [float(read_ok[REL == r].mean()) for r in range(N_DIR)]
    return dict(rel_mean_db=rel_mean.round(2).tolist(), rel_min_db=rel_min.round(2).tolist(),
                rel_max_db=rel_max.round(2).tolist(), burst_scatter_sd_db_median=float(scatter),
                burst_scatter_sd_db_p90=float(np.percentile(ild.std(-1), 90)),
                shrink_ratio_vs_echo_free_median=shrink,
                cells_correct_sign=float(cell_ok[side].mean()),
                readings_correct_sign=float(read_ok[side].mean()),
                rel_dirs_with_a_wrong_sign_cell=fail_rel,
                readings_correct_sign_by_rel=[round(x, 4) for x in per_rel_read_ok])


# ------------------------------------------------------------------ front/back classifier
def mirror_pairs():
    out = []
    for i in range(N_DIR):
        j = (20 - i) % N_DIR  # 180 - phi
        if j > i and i not in (10, 30):
            out.append((i, j))
    return out  # 18 pairs (0/20 included: dead ahead vs dead behind)


PAIRS = mirror_pairs()


def fb_accuracy(train_a, train_b, test_a, test_b, sig, rng):
    """Nearest-mean front/back classifier for one mirror pair (as fb_accuracy in
    spikes/kemar_head/spike_kemar.py), with each feature scaled by its pooled within-class
    SD on the training half (diagonal LDA; matters only when two features are combined).
    train_*/test_*: (n, d) readings; sig: (d,) internal-noise SD added to every reading."""
    def noisy(x):
        return x + rng.standard_normal(x.shape) * sig
    ta, tb, ea, eb = noisy(train_a), noisy(train_b), noisy(test_a), noisy(test_b)
    sd = np.sqrt(0.5 * (ta.var(0) + tb.var(0))) + 1e-9
    ma, mb = ta.mean(0) / sd, tb.mean(0) / sd
    ok = 0.0
    for X, own, oth in ((ea / sd, ma, mb), (eb / sd, mb, ma)):
        d1 = ((X - own) ** 2).sum(1)
        d2 = ((X - oth) ** 2).sum(1)
        ok += np.sum(d1 < d2) + 0.5 * np.sum(d1 == d2)
    return ok / (len(ea) + len(eb))


def fb_table(train_feats, test_feats, sigmas, rng, split_k=True):
    """train/test_feats: dict feature-set -> (40 rel, n, d) arrays.
    If split_k, train on the first half of the readings and test on the second (same room);
    otherwise train on all of train and test on all of test (cross-room).
    Returns {feature: {sigma_label: {mean, share_pairs_ge_90, by_pair}}}."""
    out = {}
    for fname in train_feats:
        tr, te = train_feats[fname], test_feats[fname]
        out[fname] = {}
        for lab, sig in sigmas.items():
            sig = np.asarray({"itd": [sig[0]], "ild": [sig[1]], "itd+ild": list(sig)}[fname])
            accs = []
            for i, j in PAIRS:
                if split_k:
                    n = tr.shape[1] // 2
                    accs.append(fb_accuracy(tr[i, :n], tr[j, :n], te[i, n:], te[j, n:], sig, rng))
                else:
                    accs.append(fb_accuracy(tr[i], tr[j], te[i], te[j], sig, rng))
            accs = np.array(accs)
            out[fname][lab] = dict(mean=float(accs.mean()), mean_excl_ahead_behind=float(accs[1:].mean()),
                                   share_pairs_ge_90=float(np.mean(accs >= 0.9)),
                                   by_pair={f"{9*i}/{9*j}": round(float(a), 3) for (i, j), a in zip(PAIRS, accs)})
    return out


def feats_for(itd, ild, every=1):
    """Pool readings over headings per rel. Readings are interleaved so the first half of
    every cell's K readings goes to training and the second half to testing."""
    ri = itd[..., ::every]
    rl = ild[..., ::every]
    k = ri.shape[-1]
    # order: all cells' first halves, then all cells' second halves
    def pool(t):
        out = np.zeros((N_DIR, N_DIR * k))
        for r in range(N_DIR):
            c = t[REL == r]                          # (40, k)
            out[r] = np.concatenate([c[:, : k // 2].ravel(), c[:, k // 2:].ravel()])
        return out
    pi, pl = pool(ri), pool(rl)
    return {"itd": pi[..., None], "ild": pl[..., None], "itd+ild": np.stack([pi, pl], -1)}


# ------------------------------------------------------------------ binned (what a tabular agent sees)
def bin_itd(x):
    return np.digitize(x, [-260, -40, 40.0000001, 260.0000001])   # 0 far right .. 4 far left


def bin_ild(x, e):
    return np.digitize(x, [-e, e + 1e-9])                            # 0 right, 1 center, 2 left


def fb_binned(feats, sig_i, sig_l, edge, rng):
    """Bayes classifier on (ITD bin, ILD bin) of one reading, per mirror pair: train
    histogram on first half, test on second half."""
    accs, accs_itd = [], []
    for i, j in PAIRS:
        res = []
        for use_ild in (True, False):
            def code(x):
                bi = bin_itd(x[:, 0] + rng.standard_normal(len(x)) * sig_i)
                bl = bin_ild(x[:, 1] + rng.standard_normal(len(x)) * sig_l, edge)
                return bi * 3 + bl if use_ild else bi
            a, b = feats["itd+ild"][i], feats["itd+ild"][j]
            n = len(a) // 2
            ca_tr, cb_tr, ca_te, cb_te = code(a[:n]), code(b[:n]), code(a[n:]), code(b[n:])
            ha = np.bincount(ca_tr, minlength=15)
            hb = np.bincount(cb_tr, minlength=15)
            pred_a = ha > hb
            tie = ha == hb
            ok = (np.sum(pred_a[ca_te] & ~tie[ca_te]) + 0.5 * np.sum(tie[ca_te])
                  + np.sum(~pred_a[cb_te] & ~tie[cb_te]) + 0.5 * np.sum(tie[cb_te]))
            res.append(ok / (len(ca_te) + len(cb_te)))
        accs.append(res[0])
        accs_itd.append(res[1])
    return dict(itd_bins_plus_ild_bins=float(np.mean(accs)), itd_bins_only=float(np.mean(accs_itd)))


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    rng = np.random.default_rng(2026_12_04)
    out = {"ild_tol_db": ILD_TOL_DB}
    T = {n: load_table(n) for n in ALL_TABLES}
    ef_itd, ef_ild, _ = T[ECHO_FREE]
    out["AT4_echo_free"] = at4(ef_itd, ef_ild)
    ef_itd_rel = np.array([np.median(v) for v in by_rel(np.median(ef_itd, -1))])
    ef_ild_rel = np.array([np.median(v) for v in by_rel(np.median(ef_ild, -1))])
    out["echo_free_itd_by_rel_us"] = ef_itd_rel.round(1).tolist()
    out["echo_free_ild_by_rel_db"] = ef_ild_rel.round(2).tolist()
    out["AT5"] = at5(ef_itd_rel, ef_ild_rel)
    print("AT4", out["AT4_echo_free"], "\nAT5", {k: v for k, v in out["AT5"].items() if "raw" not in k}, flush=True)

    rooms = {}
    for n in ALL_TABLES:
        itd, ild, ildb = T[n]
        med_i, med_l = np.median(itd, -1), np.median(ild, -1)
        r = {}
        if n != ECHO_FREE:
            r["AT6"] = at6(med_i, med_l, ef_itd_rel, ef_ild_rel, itd, ild)
        r["itd_by_rel_us"] = [round(float(np.mean(v)), 1) for v in by_rel(med_i)]
        r["itd_scatter_sd_us_median"] = float(np.median(itd.std(-1)))
        r["ild"] = ild_shape(med_l, ild, ef_ild_rel)
        r["ild_band_by_rel_db"] = [round(float(np.mean(v)), 2) for v in by_rel(np.median(ildb, -1))]
        rooms[n] = r
        print(n, r.get("AT6"), {k: v for k, v in r["ild"].items() if not isinstance(v, list)}, flush=True)
    out["rooms"] = rooms

    # ---- per-turn change near center -> noise scale
    def per_turn(n):
        itd_rel = np.array(rooms[n]["itd_by_rel_us"])
        ild_rel = np.array(rooms[n]["ild"]["rel_mean_db"])
        d_itd = 0.5 * (itd_rel[1] - itd_rel[39])
        d_ild = 0.5 * (ild_rel[1] - ild_rel[39])
        d_itd_b = 0.5 * (itd_rel[19] - itd_rel[21])
        d_ild_b = 0.5 * (ild_rel[19] - ild_rel[21])
        return dict(itd_one_turn_front_us=float(d_itd), ild_one_turn_front_db=float(d_ild),
                    itd_one_turn_behind_us=float(d_itd_b), ild_one_turn_behind_db=float(d_ild_b),
                    ild_scatter_db=rooms[n]["ild"]["burst_scatter_sd_db_median"],
                    itd_scatter_us=rooms[n]["itd_scatter_sd_us_median"])
    out["one_turn"] = {n: per_turn(n) for n in ALL_TABLES}
    tr = TRAIN_ROOMS
    d_itd = np.mean([out["one_turn"][n]["itd_one_turn_front_us"] for n in tr])
    d_ild = np.mean([out["one_turn"][n]["ild_one_turn_front_db"] for n in tr])
    ratio = d_ild / d_itd
    out["noise_scale"] = dict(itd_one_turn_us_train_mean=float(d_itd), ild_one_turn_db_train_mean=float(d_ild),
                              ratio_db_per_us=float(ratio), sigma_ild_at_20us=float(20 * ratio),
                              draft_ratio_db_per_us=DRAFT_RATIO)
    print("noise scale", out["noise_scale"], flush=True)
    RATIO = float(round(ratio / 0.005) * 0.005)          # rounded for use
    out["noise_scale"]["ratio_used_db_per_us"] = RATIO

    # ---- ILD bins
    edge_half = 0.5 * d_ild
    out["ild_edge_candidates_db"] = dict(half_one_turn=float(edge_half), one_turn=float(d_ild))
    EDGE = float(round(edge_half * 2) / 2)               # nearest 0.5 dB
    out["ild_edge_used_db"] = EDGE
    bins = {}
    for n in ALL_TABLES:
        itd, ild, _ = T[n]
        rl = readings_by_rel(ild)
        ri = readings_by_rel(itd)
        rec = {}
        for lab, sig_l, sig_i in (("sigma0", 0.0, 0.0), ("base", 20 * RATIO, 20.0), ("sigma80", 80 * RATIO, 80.0)):
            nl = rl + rng.standard_normal(rl.shape) * sig_l
            ni = ri + rng.standard_normal(ri.shape) * sig_i
            bl = bin_ild(nl, EDGE)
            bi = bin_itd(ni)
            rec[lab] = dict(
                ild_center_at_ahead=float(np.mean(bl[0] == 1)),
                ild_center_at_behind=float(np.mean(bl[20] == 1)),
                ild_left_at_plus1=float(np.mean(bl[1] == 2)), ild_right_at_minus1=float(np.mean(bl[39] == 0)),
                ild_left_at_behind_plus1=float(np.mean(bl[19] == 2)),
                ild_right_at_behind_minus1=float(np.mean(bl[21] == 0)),
                ild_correct_side_bin_rel2_18=float(np.mean(np.concatenate([bl[r] == 2 for r in range(2, 19)]))),
                itd_center_at_ahead=float(np.mean(bi[0] == 2)), itd_center_at_behind=float(np.mean(bi[20] == 2)),
                itd_left_at_plus1=float(np.mean(bi[1] == 3)), itd_left_at_behind_plus1=float(np.mean(bi[19] == 3)),
                itd_bin_share_by_rel=[np.bincount(bi[r], minlength=5).round(0).tolist() for r in range(N_DIR)]
                if lab == "sigma0" else None,
            )
        bins[n] = rec
    out["bins"] = bins

    # ---- front/back (b)
    sig_sets = {"sigma0": (0.0, 0.0), "base_ratio": (20.0, 20 * RATIO), "base_draft_1dB": (20.0, 1.0),
                "sigma80_ratio": (80.0, 80 * RATIO)}
    feats = {n: feats_for(*T[n][:2]) for n in ALL_TABLES}
    fb = {}
    for n in ALL_TABLES:
        fb[n] = fb_table(feats[n], feats[n], sig_sets, rng, split_k=True)
        fb[n]["binned_base"] = fb_binned(feats[n], 20.0, 20 * RATIO, EDGE, rng)
        fb[n]["binned_sigma0"] = fb_binned(feats[n], 0.0, 0.0, EDGE, rng)
        print("fb", n, {f: {s: round(v["mean"], 3) for s, v in d.items()} for f, d in fb[n].items()
                        if not f.startswith("binned")}, fb[n]["binned_base"], flush=True)
    # cross-room: means from the 4 training rooms pooled (every 4th reading of each, to keep size)
    pooled = {}
    for f in ("itd", "ild", "itd+ild"):
        pooled[f] = np.concatenate([feats_for(*T[n][:2], every=4)[f] for n in TRAIN_ROOMS], axis=1)
    cross = {}
    for n in HELDOUT_ROOMS + [ECHO_FREE]:
        cross[n] = fb_table(pooled, feats[n], sig_sets, rng, split_k=False)
        print("cross", n, {f: {s: round(v["mean"], 3) for s, v in d.items()} for f, d in cross[n].items()}, flush=True)
    out["front_back"] = fb
    out["front_back_cross_room"] = cross
    json.dump(out, open(RESULTS / "tables_summary.json", "w"), indent=1)

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ang = (np.arange(N_DIR + 1) * 9) - 180
    order = [(r + 20) % 40 for r in range(N_DIR + 1)]
    cols = {"T1": "#1f77b4", "T2": "#2ca02c", "T3": "#ff7f0e", "T4": "#d62728",
            "H1": "#9467bd", "H2": "#8c564b", "H3": "#e377c2", ECHO_FREE: "black"}
    for n in ALL_TABLES:
        m = np.array(rooms[n]["ild"]["rel_mean_db"])[order]
        ls = "-" if n == ECHO_FREE or n.startswith("T") else "--"
        axes[0].plot(ang, m, ls, color=cols[n], lw=2 if n == ECHO_FREE else 1.2, label=n)
        mi = np.array(rooms[n]["itd_by_rel_us"])[order]
        axes[1].plot(ang, mi, ls, color=cols[n], lw=2 if n == ECHO_FREE else 1.2, label=n)
    for ax, yl in ((axes[0], "ILD (dB), mean over headings of cell medians"),
                   (axes[1], "ITD (µs), mean over headings of cell medians")):
        ax.set_xlabel("source direction relative to the nose (deg, + = left, ±180 = behind)")
        ax.set_ylabel(yl)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_xticks(range(-180, 181, 45))
        ax.grid(alpha=0.3)
    axes[0].axhspan(-EDGE, EDGE, color="grey", alpha=0.15, label=f"ILD center bin ±{EDGE} dB")
    axes[1].axhspan(-40, 40, color="grey", alpha=0.15)
    for y in (-260, 260):
        axes[1].axhline(y, color="grey", ls=":", lw=0.8)
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].set_title("Early-window broadband ILD by room")
    axes[1].set_title("Early-window ITD by room")
    fig.tight_layout()
    fig.savefig(HERE / "fig_ild_vs_direction.png", dpi=120)
    print("done")
