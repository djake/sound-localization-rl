"""Tables (markdown) and the completion-by-direction figure from results/rules_summary.json.

    .venv/bin/python spikes/head_ild_pilot/analyze_rules.py      -> results/rules_tables.md, fig_completion_by_direction.png
"""
import json

import numpy as np

from common import HERE, RESULTS

R = json.load(open(RESULTS / "rules_summary.json"))
SIG = [0, 10, 20, 40, 80, 160]
SETS = ["train", "H1", "H2", "H3"]
RULES = ["random", "declare_now", "oracle", "no_memory", "check", "check_k2", "check_k4",
         "both_cues", "both_cues_k2", "both_cues_k4", "both_tiebreak", "both_tiebreak_k2"]
L = []


def p(s=""):
    L.append(s)


for st in SETS:
    p(f"### Room set: {st}  (40,000 episodes per cell; reward 1000 unless noted)\n")
    p("| Rule | " + " | ".join(f"σ {s}" for s in SIG) + " |")
    p("|---|" + "---|" * len(SIG))
    for r in RULES:
        p(f"| {r} | " + " | ".join(
            f"{R['cells'][f'{st}|{s}'][r]['return_1000']:.1f} ± {R['cells'][f'{st}|{s}'][r]['se_1000']:.1f}"
            for s in SIG) + " |")
    p()
    p("Completion / mean actions / mean listens / timeouts:\n")
    p("| Rule | " + " | ".join(f"σ {s}" for s in SIG) + " |")
    p("|---|" + "---|" * len(SIG))
    for r in RULES[2:]:
        cells = []
        for s in SIG:
            c = R["cells"][f"{st}|{s}"][r]
            cells.append(f"{100*c['completion']:.1f}% / {c['n_actions']:.1f} / {c['n_listens']:.2f} / {100*c['timeout']:.1f}%")
        p(f"| {r} | " + " | ".join(cells) + " |")
    p()
    p("Reward 100 (return ± SE):\n")
    p("| Rule | " + " | ".join(f"σ {s}" for s in SIG) + " |")
    p("|---|" + "---|" * len(SIG))
    for r in RULES[2:]:
        p(f"| {r} | " + " | ".join(
            f"{R['cells'][f'{st}|{s}'][r]['return_100']:.2f} ± {R['cells'][f'{st}|{s}'][r]['se_100']:.2f}"
            for s in SIG) + " |")
    p()
    p("Paired differences (return, reward 1000 / reward 100, ± SE):\n")
    pairs = list(R["paired"][f"{st}|0"].keys())
    p("| Difference | " + " | ".join(f"σ {s}" for s in SIG) + " |")
    p("|---|" + "---|" * len(SIG))
    for k in pairs:
        cells = []
        for s in SIG:
            d = R["paired"][f"{st}|{s}"][k]
            cells.append(f"{d['r1000'][0]:+.1f} ± {d['r1000'][1]:.1f} / {d['r100'][0]:+.2f} ± {d['r100'][1]:.2f}")
        p(f"| {k} | " + " | ".join(cells) + " |")
    p()
    p("Completion near ahead (starts within ±18°) / near behind / directly behind:\n")
    p("| Rule | " + " | ".join(f"σ {s}" for s in SIG) + " |")
    p("|---|" + "---|" * len(SIG))
    for r in ["no_memory", "check", "check_k2", "both_cues", "both_cues_k2", "both_tiebreak", "both_tiebreak_k2"]:
        cells = []
        for s in SIG:
            c = R["cells"][f"{st}|{s}"][r]
            cells.append(f"{100*c['completion_near_ahead']:.0f} / {100*c['completion_near_behind']:.0f} / {100*c['completion_behind']:.0f}")
        p(f"| {r} | " + " | ".join(cells) + " |")
    p()
open(RESULTS / "rules_tables.md", "w").write("\n".join(L))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
ang = np.arange(41) * 9 - 180
order = [(r + 20) % 40 for r in range(41)]
cols = {"no_memory": "#7f7f7f", "check": "#1f77b4", "check_k2": "#aec7e8", "both_cues": "#d62728",
        "both_cues_k2": "#ff9896", "both_tiebreak": "#2ca02c"}
for ax, s in zip(axes, (20, 40, 80)):
    for r, c in cols.items():
        y = np.array(R["cells"][f"train|{s}"][r]["completion_by_dir"])[order]
        ax.plot(ang, 100 * y, color=c, label=r, lw=1.5)
    ax.set_title(f"Training rooms, σ_ITD = {s} µs (σ_ILD = {R['ratio_db_per_us']*s:.1f} dB)")
    ax.set_xlabel("starting direction of the source (deg, + = left, ±180 = behind)")
    ax.set_xticks(range(-180, 181, 45))
    ax.grid(alpha=0.3)
axes[0].set_ylabel("completion (%)")
axes[0].legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(HERE / "fig_completion_by_direction.png", dpi=120)
print("\n".join(L[:40]))
