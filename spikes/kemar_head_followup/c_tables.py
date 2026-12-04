"""Print the Markdown tables used in RESULTS.md from c_summary*.json (no new computation)."""
import json

from common import OUT

S = json.load(open(OUT / "c_summary.json"))
N = json.load(open(OUT / "c_summary_snr20.json"))
E = json.load(open(OUT / "c_summary_snr20either.json"))


def row(summary, model, lag, placement, length, taper, band):
    for r in summary["rows"]:
        if (r["model"], int(r["lag_us"]), r["placement"], r["length_ms"], r["taper"], r["band"]) == \
                (model, lag, placement, length, taper, band):
            return r
    raise KeyError((model, lag, placement, length, taper, band))


def fmt(r):
    return (f"{r['med_abs_us']:.1f} | {100 * r['gt1s']:.1f}% | {100 * r['gt100']:.1f}% | {100 * r['wrong_side']:.1f}% | "
            f"{r['scatter_us']:.1f} | **{100 * r['at6_cells']:.1f}%** | {r['at6_wrong_cells']} | {100 * r['ef_gt1s']:.1f}%")


HDR = ("| Setting | Median error (µs) | > 1 sample | > 100 µs | Wrong side | Scatter (µs) | Cells within 1 sample (AT6) "
       "| Cells wrong side | Echo-free room: > 1 sample |\n|---|---|---|---|---|---|---|---|---|")

for model, lag in (("head", 1000), ("points", 524)):
    print(f"\n#### {model}, plain GCC-PHAT (hard cut, all frequencies), lag ±{lag} µs\n")
    print(HDR)
    print(f"| full 100 ms from emission | {fmt(row(S, model, lag, 'full', 100, 'hard', 'all'))} |")
    for pl, name in (("known", "known time"), ("det0.1", "detected")):
        for L in (1, 2, 3, 5, 8, 10, 15, 20, 30, 50):
            print(f"| {name}, {L} ms | {fmt(row(S, model, lag, pl, L, 'hard', 'all'))} |")

print("\n#### head, lag ±1000 µs: taper and band, 5 ms window\n")
print(HDR)
for pl in ("known", "det0.1", "det0.25", "det0.5"):
    for tp, bd in (("hard", "all"), ("hann", "all"), ("hann", "200-20k"), ("hard", "200-8k"), ("hann", "200-8k")):
        print(f"| {pl}, 5 ms, {tp}, {bd} | {fmt(row(S, 'head', 1000, pl, 5, tp, bd))} |")

print("\n#### Recommended (Hann, 200 Hz-8 kHz, detected onset at 10%) by window length\n")
print(HDR)
for model, lag in (("head", 1000), ("points", 524), ("points", 1000)):
    for L in (2, 3, 5, 8, 10, 15, 20):
        print(f"| {model} ±{lag}, {L} ms | {fmt(row(S, model, lag, 'det0.1', L, 'hann', '200-8k'))} |")
    print(f"| {model} ±{lag}, full 100 ms (Hann, band) | {fmt(row(S, model, lag, 'full', 100, 'hann', '200-8k'))} |")

print("\n#### 20 dB mic SNR, headings 0/10/20/30 (160 cells)\n")
print(HDR)
for model, lag in (("head", 1000), ("points", 524)):
    for pl, tp, bd, L in (("full", "hard", "all", 100), ("known", "hann", "200-8k", 5), ("det0.1", "hann", "200-8k", 5),
                          ("det0.25", "hann", "200-8k", 5), ("det0.1", "hard", "all", 5)):
        print(f"| {model}: {pl}, {L} ms, {tp}, {bd} (combined detector) | {fmt(row(N, model, lag, pl, L, tp, bd))} |")
    print(f"| {model}: det0.1, 5 ms, hann, 200-8k (per-channel detector) | {fmt(row(E, model, lag, 'det0.1', 5, 'hann', '200-8k'))} |")

print("\nonset detector, noise-free:", json.dumps(S["onset_detector"]))
print("onset detector, 20 dB:", json.dumps(N["onset_detector"]))
print("onset detector, 20 dB per-channel:", json.dumps(E["onset_detector"]))
r = row(S, "head", 1000, "det0.1", 5, "hann", "200-8k")
print("\nrecommended head: heading0 AT6", r["heading0_at6_cells"], "vs broadband table med", r["vs_table_med_abs_us"],
      "AT6 vs table", r["vs_table_at6_cells"], "ref vs table max", r["ref_vs_broadband_table_max_us"])
for model, lag in (("head", 524), ("points", 1000)):
    r = row(S, model, lag, "det0.1", 5, "hann", "200-8k")
    print(model, lag, fmt(r))
