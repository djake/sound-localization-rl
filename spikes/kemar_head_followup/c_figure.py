"""One figure for RESULTS.md: how often a reading misses its echo-free value, vs. window length.

Reads c_summary.json (c_analyze.py). Writes fig_window_sweep.png.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import OUT, LAG_HEAD_US, LAG_POINTS_US  # noqa: E402

rows = json.load(open(OUT / "c_summary.json"))["rows"]
LINES = [  # (label, placement, taper, band, color)
    ("Plain, placed from known emission time", "known", "hard", "all", "#2a78d6"),
    ("Plain, placed from detected onset", "det0.1", "hard", "all", "#eb6834"),
    ("Hann taper + 200 Hz–8 kHz, detected onset", "det0.1", "hann", "200-8k", "#1baf7a"),
]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, facecolor="#fcfcfb")
for ax, (model, lag, title) in zip(axes, [("head", LAG_HEAD_US, "Simulated head (lag ±1 ms)"),
                                          ("points", LAG_POINTS_US, "Point mics (lag ±b/c)")]):
    ax.set_facecolor("#fcfcfb")
    for label, pl, tp, bd, col in LINES:
        r = sorted([x for x in rows if x["model"] == model and x["lag_us"] == lag and x["placement"] == pl
                    and x["taper"] == tp and x["band"] == bd], key=lambda x: x["length_ms"])
        ax.plot([x["length_ms"] for x in r], [100 * x["gt1s"] for x in r], color=col, lw=2,
                marker="o", ms=5, label=label)
        full = [x for x in rows if x["model"] == model and x["lag_us"] == lag and x["placement"] == "full"
                and x["taper"] == tp and x["band"] == bd][0]
        ax.plot([100], [100 * full["gt1s"]], marker="s", ms=7, color=col, ls="none")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "50", "full\n100"])
    ax.set_xlabel("Analysis window after the direct sound (ms)", color="#52514e")
    ax.set_title(title, color="#0b0b0b", fontsize=11, loc="left")
    ax.grid(True, color="#e6e5e1", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#52514e")
axes[0].set_ylabel("Readings off by more than 1 sample (%)", color="#52514e")
axes[1].legend(frameon=False, fontsize=8.5, loc="center right", title="Squares: full 100 ms window from emission", title_fontsize=8)
fig.suptitle("RT60 target 0.4 s, all 1,600 cells x 20 bursts, against the echo-free reading of the same setting",
             fontsize=9.5, color="#52514e", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "fig_window_sweep.png", dpi=130, facecolor="#fcfcfb")
print("wrote", OUT / "fig_window_sweep.png")
