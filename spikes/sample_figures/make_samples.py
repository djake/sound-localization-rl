"""Sample versions of the report's figures (spec/components/analysis.md, F1-F13), from spike data.

For laying out the report only. Every figure is stamped "SAMPLE" with its data source. Final
figures come from the real build (tasks.md, W20). Differences from the final design are noted in
each stamp, for example where a spike used the 5 ms ILD window instead of 50 ms.

Run from the repository root:
    .venv/bin/python spikes/sample_figures/make_samples.py
Writes report/figures/samples/F*.pdf and .png.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "report/figures/samples"
TABLES = REPO / "spikes/shared_tables/tables"
SP = REPO / "spikes"

# --- style (dataviz reference palette; categorical slots in fixed order) ---------------------------
SARSA, QL = "#257de0", "#f47230"          # slot 1 blue, slot 2 orange: one colour per algorithm
INK, INK2 = "#191919", "#666666"
GRID = "#e6e6e6"
RULE_GREYS = {"check + 2": "#3d3d3d", "both cues": "#6b6b6b", "check": "#9a9a9a", "no memory": "#bdbdbd"}
RULE_STYLES = {"check + 2": "-", "both cues": "--", "check": "-.", "no memory": ":"}
BLUE_RAMP = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "legend.frameon": False, "savefig.dpi": 200, "figure.dpi": 100,
    "pdf.fonttype": 42,
})
W1, W2 = 3.4, 6.9   # single- and double-column widths, inches


def stamp(fig, text, y=-0.09):
    fig.text(0.995, y, f"SAMPLE · {text}", ha="right", va="top", fontsize=5.5, color="#a0a0a0")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def load_table(tid):
    d = np.load(TABLES / f"{tid}__white50__kemar.npz", allow_pickle=False)
    return d["itd_us"], d["ild_db"], json.loads(str(d["meta_json"]))


def by_relative(a):
    """Median over headings of each cell's median, indexed by relative direction 0..39 (0 = ahead)."""
    med = np.median(a, axis=2)
    h = np.arange(40)
    return np.array([np.median(med[h, (h + r) % 40]) for r in range(40)]), med


def rel_deg():
    r = np.arange(40)
    return np.where(r <= 20, r * 9, (r - 40) * 9)   # -171..180, positive = left


def jload(p):
    return json.loads((SP / p).read_text())


# --- data -----------------------------------------------------------------------------------------
PILOT_RULES = jload("head_ild_pilot/results/rules_summary.json")["cells"]
PILOT_LEARN = jload("head_ild_pilot/results/learning_summary.json")["cells"]
CURVES = np.load(SP / "head_ild_pilot/results/learning_curves.npz")
IW = jload("ild_window/results/learning_summary.json")["main"]
OQ = jload("oq22_ho4/results/learning_summary.json")["cells"]
ROOMS = jload("head_ild_pilot/results/rooms.json")
SIGMAS = [10, 20, 40, 80, 160]
RULES = {"no memory": "no_memory", "check": "check", "check + 2": "check_k2", "both cues": "both_cues"}
RT60 = {"echo_free": 0.0, "T1": 0.19, "T2": 0.41, "T3": 0.60, "T4": 0.72,
        "H1": 0.22, "H2": 0.55, "H3": 0.41, "HO4": 0.71}
NAME = {"echo_free": "echo-free", "H1": "HO1", "H2": "HO2", "H3": "HO3"}


def room_stats(algo, sigma):
    """Per-room test return (median, min, max) and other medians, 50 ms ILD, trained on T1-T4."""
    rooms = dict(IW[f"BI|w50|{algo}|s{sigma}|T1+T2+T3+T4"]["rooms"])
    oq = OQ[f"{'q' if algo == 'q' else 'sarsa'}|{sigma}"]["rooms"]
    rooms["HO4"] = oq["HO4"]
    return rooms


# --- F1 -------------------------------------------------------------------------------------------
def f1():
    itd, ild, _ = load_table("echofree")
    x = rel_deg()
    order = np.argsort(x)
    fig, axs = plt.subplots(2, 1, figsize=(W1, 3.6), sharex=True)
    for ax, a, lab in ((axs[0], itd, "ITD (µs)"), (axs[1], ild, "ILD (dB)")):
        m, med = by_relative(a)
        h = np.arange(40)
        q1 = np.array([np.percentile(med[h, (h + r) % 40], 25) for r in range(40)])
        q3 = np.array([np.percentile(med[h, (h + r) % 40], 75) for r in range(40)])
        ax.fill_between(x[order], q1[order], q3[order], color=SARSA, alpha=0.2, lw=0)
        ax.plot(x[order], m[order], color=SARSA, marker="o", ms=3)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_ylabel(lab)
    axs[1].set_xlabel("Source direction relative to the nose (°, positive = left)")
    axs[1].set_xticks([-180, -90, 0, 90, 180])
    axs[0].set_title("Echo-free head table: the two cues by direction")
    stamp(fig, "shared tables; KEMAR overlay omitted")
    save(fig, "F1_cues_by_direction")


# --- F2 -------------------------------------------------------------------------------------------
def f2():
    x = rel_deg()
    order = np.argsort(x)
    rooms = [("echofree", "echo-free", 0.0), ("t1", "T1", 0.19), ("ho1", "HO1", 0.22), ("t2", "T2", 0.41),
             ("ho3", "HO3", 0.41), ("ho2", "HO2", 0.55), ("t3", "T3", 0.60), ("ho4", "HO4", 0.71), ("t4", "T4", 0.72)]
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    for i, (tid, name, rt) in enumerate(rooms):
        m, _ = by_relative(load_table(tid)[1])
        if tid == "echofree":
            ax.plot(x[order], m[order], color=INK, lw=1.8, label="echo-free")
        else:
            c = BLUE_RAMP[min(int(rt / 0.75 * len(BLUE_RAMP)), len(BLUE_RAMP) - 1)]
            ax.plot(x[order], m[order], color=c, lw=1.2, label=f"{name} ({rt:.2f} s)")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xlabel("Source direction relative to the nose (°)")
    ax.set_ylabel("ILD, 50 ms window (dB)")
    ax.set_title("Echoier rooms wash out the loudness cue")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=6, title="room (RT60)", title_fontsize=6)
    stamp(fig, "shared tables")
    save(fig, "F2_ild_by_room")


# --- F3 -------------------------------------------------------------------------------------------
def curve_band(key):
    c = CURVES[key]
    return np.median(c, 0), np.percentile(c, 25, 0), np.percentile(c, 75, 0)


def f3():
    x = CURVES["x"] / 1000
    m, lo, hi = curve_band("BI_sarsa_20")
    best = float(PILOT_LEARN["BI|sarsa|20"]["best_rule_val_return"])
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    ax.fill_between(x, lo, hi, color=SARSA, alpha=0.2, lw=0)
    ax.plot(x, m, color=SARSA, label="SARSA (median, IQR of 16 seeds)")
    ax.axhline(best, color=INK2, ls="--", lw=1, label=f"best rule ({best:.0f})")
    ax.set_ylim(975, 991)
    ax.set_xlabel("Training episodes (thousands)")
    ax.set_ylabel("Validation return")
    ax.set_title("Learning curve at base noise (σ = 20 µs)")
    ax.legend(loc="lower right")
    stamp(fig, "head+ILD pilot, 5 ms ILD window")
    save(fig, "F3_learning_curve")


# --- F4 -------------------------------------------------------------------------------------------
def f4():
    x = rel_deg()
    order = np.argsort(x)
    fig, ax = plt.subplots(figsize=(W2, 2.4))
    for lo, hi in ((-18, 18), (162, 180), (-180, -162)):
        ax.axvspan(lo - 4.5, hi + 4.5, color="#f0efec", lw=0)
    for label, key in RULES.items():
        c = np.array(PILOT_RULES["train|80"][key]["completion_by_dir"])
        ax.plot(x[order], 100 * c[order], color=RULE_GREYS[label], ls=RULE_STYLES[label], lw=1.1, label=label)
    c = np.array(json.loads(str(PILOT_LEARN["BI|sarsa|80"]["completion_by_dir_median"]).replace("'", '"'))
                 if isinstance(PILOT_LEARN["BI|sarsa|80"]["completion_by_dir_median"], str)
                 else PILOT_LEARN["BI|sarsa|80"]["completion_by_dir_median"])
    ax.plot(x[order], 100 * c[order], color=SARSA, lw=2, marker="o", ms=3, label="SARSA (median of 16 seeds)")
    ax.set_xticks([-180, -135, -90, -45, 0, 45, 90, 135, 180])
    ax.set_xlabel("Starting direction of the source relative to the nose (°); shaded = within 18° of ahead or behind")
    ax.set_ylabel("Completion (%)")
    ax.set_title("Where front–back failures happen (σ = 80 µs)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=6.5)
    stamp(fig, "head+ILD pilot, 5 ms ILD window", y=-0.24)
    save(fig, "F4_completion_by_direction")


# --- F5 -------------------------------------------------------------------------------------------
ROOM_ORDER = ["echo_free", "T1", "H1", "T2", "H3", "H2", "T3", "HO4", "T4"]   # by RT60


def f5():
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    xs = np.arange(len(ROOM_ORDER))
    for sigma, col, off in ((20, "#84b9f3", -0.12), (80, "#1757ac", 0.12)):
        st = room_stats("sarsa", sigma)
        med = [100 * st[r]["turn_before_declare_when_first_centered"]["median"] for r in ROOM_ORDER]
        mn = [100 * st[r]["turn_before_declare_when_first_centered"]["min"] for r in ROOM_ORDER]
        ax.vlines(xs + off, mn, med, color=col, lw=1)
        ax.plot(xs + off, med, "o", color=col, ms=5, mec="white", mew=0.8, label=f"σ = {sigma} µs")
    ax.set_xticks(xs, [NAME.get(r, r) for r in ROOM_ORDER], rotation=45)
    ax.set_ylabel("Turned before declaring (%)")
    ax.set_title("H2: turning when the first reading is centered\n(SARSA, rooms ordered by RT60; line = worst seed)")
    ax.legend(loc="lower left")
    stamp(fig, "ILD window + OQ22/HO4 spikes; first reading centred, not ±18°", y=-0.17)
    save(fig, "F5_turn_before_declare")


# --- F6 / F7 / F8 ---------------------------------------------------------------------------------
def rule_series(field):
    return {lab: [PILOT_RULES[f"train|{s}"][key][field] for s in SIGMAS] for lab, key in RULES.items()}


def agent_points(field):
    out = {}
    for algo, col in (("sarsa", SARSA), ("q", QL)):
        pts = []
        for s in (20, 80):
            c = PILOT_LEARN[f"BI|{algo}|{s}"]
            if field == "return":
                pts.append((s, float(c["final_return_median"]), float(c["final_return_min"]), float(c["final_return_max"])))
            else:
                v = float(c["listens_median"])
                pts.append((s, v, v, v))
        out[algo] = (col, pts)
    return out


def f6():
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    for lab, ys in rule_series("return_1000").items():
        ax.plot(SIGMAS, ys, color=RULE_GREYS[lab], ls=RULE_STYLES[lab], lw=1.1, marker="o", ms=3, label=lab)
    for algo, (col, pts) in agent_points("return").items():
        s, m, lo, hi = zip(*pts)
        ax.errorbar(np.array(s) * (1.06 if algo == "q" else 0.94), m, yerr=[np.subtract(m, lo), np.subtract(hi, m)],
                    fmt="o", color=col, ms=5, mec="white", mew=0.8, capsize=0, lw=1.2,
                    label="SARSA" if algo == "sarsa" else "Q-learning")
    ax.axhline(989, color=INK2, lw=0.6, ls=":")
    ax.text(10.5, 990, "oracle 989", fontsize=6, color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(SIGMAS, [str(s) for s in SIGMAS])
    ax.minorticks_off()
    ax.set_ylim(700, 1000)
    ax.set_xlabel("Internal noise σ (µs, log scale)")
    ax.set_ylabel("Test return")
    ax.set_title("H3: return as noise rises")
    ax.legend(loc="lower left", ncol=2)
    stamp(fig, "head+ILD pilot, 5 ms ILD; agents only at 20 and 80 µs")
    save(fig, "F6_return_vs_noise")


def f7():
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    for lab, ys in rule_series("n_listens").items():
        ax.plot(SIGMAS, ys, color=RULE_GREYS[lab], ls=RULE_STYLES[lab], lw=1.1, marker="o", ms=3, label=lab)
    for algo, (col, pts) in agent_points("listens").items():
        s, m, _, _ = zip(*pts)
        ax.plot(s, m, "o", color=col, ms=6, mec="white", mew=0.8, label="SARSA" if algo == "sarsa" else "Q-learning")
    ax.set_xscale("log")
    ax.set_xticks(SIGMAS, [str(s) for s in SIGMAS])
    ax.minorticks_off()
    ax.set_xlabel("Internal noise σ (µs, log scale)")
    ax.set_ylabel("Listens per episode")
    ax.set_title("H3: listening rises with noise")
    ax.legend(loc="upper left", ncol=2)
    stamp(fig, "head+ILD pilot, 5 ms ILD; agents only at 20 and 80 µs")
    save(fig, "F7_listens_vs_noise")


def f8():
    turns, listens, declares = [], [], []
    for s in SIGMAS:
        c = PILOT_RULES[f"train|{s}"]["check_k2"]
        d = 1 - c["timeout"]
        listens.append(c["n_listens"])
        declares.append(d)
        turns.append(c["n_actions"] - c["n_listens"] - d)
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    xs = np.arange(len(SIGMAS))
    b1 = ax.bar(xs, turns, 0.6, color=SARSA, label="turns", edgecolor="white", linewidth=1)
    b2 = ax.bar(xs, listens, 0.6, bottom=turns, color="#00b894", label="listens", edgecolor="white", linewidth=1)
    ax.bar(xs, declares, 0.6, bottom=np.add(turns, listens), color="#f2a600", label="declare", edgecolor="white", linewidth=1)
    ax.set_xticks(xs, [str(s) for s in SIGMAS])
    ax.set_xlabel("Internal noise σ (µs)")
    ax.set_ylabel("Actions per episode")
    ax.set_title("Action mix as noise rises (check + 2 rule shown)")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    stamp(fig, "head+ILD pilot rules; the agents' mix wasn't recorded")
    save(fig, "F8_action_mix")


# --- F9 / F10 -------------------------------------------------------------------------------------
TRAIN = ["T1", "T2", "T3", "T4"]
HELD = ["H1", "H2", "H3", "HO4"]


def f9():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4))
    order = TRAIN + HELD + ["echo_free"]
    xs = np.arange(len(order))
    for ax, sigma in zip(axs, (20, 80)):
        st = room_stats("sarsa", sigma)
        ax.axvspan(3.5, 7.5, color="#f0efec", lw=0)
        med = [st[r]["return_1000"]["median"] for r in order]
        lo = [st[r]["return_1000"]["min"] for r in order]
        hi = [st[r]["return_1000"]["max"] for r in order]
        ax.vlines(xs, lo, hi, color=SARSA, lw=1.2)
        ax.plot(xs, med, "o", color=SARSA, ms=5, mec="white", mew=0.8)
        ax.set_xticks(xs, [NAME.get(r, r) for r in order], rotation=45)
        ax.set_title(f"σ = {sigma} µs")
        ax.text(5.5, ax.get_ylim()[1], "held out", ha="center", va="top", fontsize=6.5, color=INK2)
    axs[0].set_ylabel("Test return (median, range of 8 seeds)")
    fig.suptitle("H4: training rooms vs rooms never trained in (SARSA)", fontsize=9, y=1.04)
    stamp(fig, "ILD window + OQ22/HO4 spikes, 50 ms ILD", y=-0.17)
    save(fig, "F9_rooms")


def f10():
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    for algo, col, lab, dx in (("sarsa", SARSA, "SARSA", -0.006), ("q", QL, "Q-learning", 0.006)):
        st = room_stats(algo, 80)
        for r in ROOM_ORDER:
            v = st[r]["return_1000"]
            ax.vlines(RT60[r] + dx, v["min"], v["max"], color=col, lw=0.9, alpha=0.6)
        ax.plot([RT60[r] + dx for r in ROOM_ORDER], [st[r]["return_1000"]["median"] for r in ROOM_ORDER],
                "o", color=col, ms=5, mec="white", mew=0.8, label=lab)
    g = IW["BI|w50|sarsa|s80|T1+T2+T3+T4"]["rooms"]["T4"]["minus_echo_free"]
    ax.set_xlabel("Measured RT60, 500 Hz–4 kHz (s); echo-free at 0")
    ax.set_ylabel("Test return (median, range of 8 seeds)")
    ax.set_title("H5: echoier rooms are harder (σ = 80 µs)")
    ax.text(0.98, 0.95, f"SARSA, echo-free − T4:\n{-g['median']:.1f} points (median)", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.5, color=INK2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.32, 0.0))
    stamp(fig, "ILD window + OQ22/HO4 spikes, 8 seeds (final: 30)")
    save(fig, "F10_room_effect")


# --- F11 ------------------------------------------------------------------------------------------
def f11():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5))
    alphas, eps = [0.003, 0.01, 0.03, 0.1], [0.05, 0.1, 0.2, 0.3]
    for ax, name in zip(axs, ("SARSA", "Q-learning")):
        ax.imshow(np.zeros((4, 4)), cmap="Greys", vmin=0, vmax=8, origin="lower")
        ax.set_xticks(range(4), [str(e) for e in eps])
        ax.set_yticks(range(4), [str(a) for a in alphas])
        ax.set_xlabel("Starting exploration rate ε")
        ax.set_title(name)
        ax.grid(False)
        ax.text(1.5, 1.5, "E4 not yet run", ha="center", va="center", fontsize=8, color=INK2)
    axs[0].set_ylabel("Starting learning rate")
    fig.suptitle("Sensitivity to learning rate and exploration (median validation return)", fontsize=9, y=1.04)
    stamp(fig, "LAYOUT PLACEHOLDER, no data")
    save(fig, "F11_hyperparameter_grid")


# --- F12 ------------------------------------------------------------------------------------------
def f12():
    sys.path.insert(0, str(SP / "oq22_ho4"))
    from scaffold.env import SoundEnv, TableFrontEnd   # noqa: E402
    from scaffold.states import OptionBI               # noqa: E402
    itd, ild, _ = load_table("t4")
    fe = TableFrontEnd({"T4": (itd, ild)})
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4), sharey=True)
    marker = {0: ("^", "turn left"), 1: ("v", "turn right"), 2: ("o", "listen"), 3: ("*", "declare")}
    for ax, sigma in zip(axs, (20, 80)):
        q = np.load(REPO / f".cache/oq22_ho4/learn/main_BI_w50_sarsa_s{sigma}_seed0.npz")["q"]
        env = SoundEnv(fe, ["T4"], sigma_itd_us=sigma, sigma_ild_db=0.025 * sigma, seed=0, eval_seed=20261116)
        for ep, col in ((20, SARSA), (60, "#0e3d7e")):
            sb = OptionBI(ild_edge_db=1.0)
            obs = env.reset("test", ep)
            s = sb.reset(obs)
            phis, acts = [], []
            done = False
            while not done:
                h = env.hidden_state()
                phis.append(((h["source_idx"] - h["heading_idx"] + 20) % 40 - 20) * 9)
                a = int(np.argmax(q[s]))
                acts.append(a)
                obs, _, done = env.step(a)
                if not done:
                    s = sb.update(a, obs)
            phis = [abs(p) for p in phis]   # angle between nose and source, 0-180
            t = np.arange(len(phis))
            ax.plot(t, phis, color=col, lw=1, alpha=0.7)
            for ti, p, a in zip(t, phis, acts):
                ax.plot(ti, p, marker[a][0], color=col, ms=6 if a != 3 else 9, mec="white", mew=0.6)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(f"σ = {sigma} µs")
        ax.set_xlabel("Step")
    axs[0].set_ylabel("Angle between nose and source (°)")
    axs[0].set_yticks([0, 45, 90, 135, 180])
    handles = [plt.Line2D([], [], marker=m, ls="", color=INK2, label=l) for m, l in marker.values()]
    axs[1].legend(handles=handles, loc="upper right", fontsize=6.5)
    fig.suptitle("Example episodes starting with the source dead behind (SARSA, room T4)", fontsize=9, y=1.04)
    stamp(fig, "replayed from OQ22/HO4 spike Q tables, seed 0")
    save(fig, "F12_example_episodes")


# --- F13 ------------------------------------------------------------------------------------------
def f13():
    x = CURVES["x"] / 1000
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5))
    for algo, col, lab in (("sarsa", SARSA, "SARSA"), ("q", QL, "Q-learning")):
        m, lo, hi = curve_band(f"BI_{algo}_20")
        axs[0].fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        axs[0].plot(x, m, color=col, label=lab)
    axs[0].set_ylim(975, 991)
    axs[0].set_xlabel("Training episodes (thousands)")
    axs[0].set_ylabel("Validation return")
    axs[0].set_title("Learning curves, σ = 20 µs (median, IQR)")
    axs[0].legend(loc="lower right")
    xs = np.arange(2)
    for algo, col, lab, dx in (("sarsa", SARSA, "SARSA", -0.08), ("q", QL, "Q-learning", 0.08)):
        meds, los, his = [], [], []
        for s in (20, 80):
            st = room_stats(algo, s)
            meds.append(np.mean([st[r]["return_1000"]["median"] for r in TRAIN]))
            los.append(np.mean([st[r]["return_1000"]["min"] for r in TRAIN]))
            his.append(np.mean([st[r]["return_1000"]["max"] for r in TRAIN]))
        axs[1].errorbar(xs + dx, meds, yerr=[np.subtract(meds, los), np.subtract(his, meds)], fmt="o", color=col,
                        ms=5, mec="white", mew=0.8, capsize=0, lw=1.2, label=lab)
    axs[1].set_xticks(xs, ["σ = 20 µs", "σ = 80 µs"])
    axs[1].set_xlim(-0.5, 1.5)
    axs[1].set_ylabel("Test return, training rooms")
    axs[1].set_title("Test return (median, range of 8 seeds)")
    axs[1].legend(loc="lower left")
    fig.suptitle("Algorithm comparison: Q-learning vs SARSA", fontsize=9, y=1.04)
    stamp(fig, "curves: head+ILD pilot, 5 ms ILD; returns: ILD window spike, 50 ms ILD")
    save(fig, "F13_algorithm_comparison")


if __name__ == "__main__":
    for f in (f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13):
        f()
