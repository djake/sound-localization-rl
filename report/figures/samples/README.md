# Sample figures (for laying out the report)

These are stand-ins for figures F1–F13 in `spec/components/analysis.md`, made from spike data so the report can be laid out before the build. **They are not results.** Each one is stamped "SAMPLE" with its data source. The real figures come from the build (`spec/tasks.md`, task W20) and will have the same names and shapes.

Regenerate with `.venv/bin/python spikes/sample_figures/make_samples.py`. The F12 replay uses the spikes' local cache, so it only runs on Harris's laptop.

| Figure | For | How it differs from the final |
|---|---|---|
| F1 cues by direction | E0, methods | KEMAR overlay left out |
| F2 loudness by room | Methods, H5 setup | Final data |
| F3 learning curve | H1 | 5 ms ILD window (final: 50 ms) |
| F4 completion by starting direction | H2 | 5 ms ILD window |
| F5 turned before declaring, per room | H2 | "First reading centred" instead of the ±18° measure |
| F6 return vs noise | H3 | 5 ms ILD; agents only at σ 20 and 80 µs |
| F7 listens vs noise | H3 | Same as F6 |
| F8 action mix vs noise | Strategy | Shows the check + 2 rule; agents' mix wasn't recorded |
| F9 training vs held-out rooms | H4 | 8 seeds (final: 30) |
| F10 room effect | H5 | 8 seeds (final: 30) |
| F11 learning rate × ε grid | E4 | Empty placeholder |
| F12 example episodes | H2, strategy | Real episodes from a spike's saved SARSA table |
| F13 Q-learning vs SARSA | Comparison section | Mixed sources, noted on the figure |

PDFs are for LaTeX; PNGs are for viewing. Single-column figures are 3.4 in wide, two-column 6.9 in.
