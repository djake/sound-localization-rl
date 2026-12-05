"""Re-verify this spike's key claims with plain asserts. ~1 min.

    .venv/bin/python spikes/oq22_ho4/check.py

1. OQ22 headline numbers recomputed from the tables (T1-T4 pooled, 50 ms, base noise):
   continuous ITD + ILD < 90% (pass), binned, and dead ahead vs dead behind about 50%; the
   5 ms baseline reproduces the pilot's per-room figures (81.5%, binned 54.3%).
2. HO4: materials not used by T1-T4 / HO1-HO3, measured RT60 re-measured (>= 0.6 s, in
   0.65-0.8 s), wall clearance >= 0.3 m, a few cells recomputed independently from the
   stored 110 ms responses (ITD, 5 ms and 50 ms ILD).
3. HO4's AT6 (ITD and ILD sign check) recomputed.
4. One rule (check + 2 and both-cues tie-break at sigma 80 on HO4) re-scored on 40,000 episodes.
5. One learner (SARSA, sigma 80, seed 0) re-scored on HO4 from its full-precision Q table, and
   its Q table matches the ILD window spike's rounded one.
"""
import json
import time

from common_o import *  # noqa: F401,F403
import common_o

T0 = time.perf_counter()
ok = lambda msg: print(f"  ok  {msg}", flush=True)  # noqa: E731

# ---------------------------------------------------------------- 1. OQ22
import part_a_frontback as A  # noqa: E402

S = json.load(open(RESULTS / "oq22_summary.json"))
pooled = {w: np.concatenate([A.halves(load_itd(n).astype(float), load_ild(n, w).astype(float)) for n in TRAIN_ROOMS], axis=2)
          for w in ("w5", "w50")}
r50 = A.run_room(pooled["w50"], "w50", seed=50)          # same seed as part_a for 'T1-T4' (index 0)
c = r50["s20"]["continuous_itd+ild"]
b = r50["s20"]["binned_itd+ild"]
assert c["mean_all19"] == S["rooms"]["T1-T4"]["w50"]["s20"]["continuous_itd+ild"]["mean_all19"]
assert c["mean_all19"] < 0.90, c["mean_all19"]
assert 0.77 < c["mean_all19"] < 0.79 and 0.785 < c["mean_excl_0_180"] < 0.805
assert 0.525 < b["mean_all19"] < 0.545
assert abs(c["pair_0_180"] - 0.5) < 0.03 and abs(b["pair_0_180"] - 0.5) < 0.03
for p in ("72/108", "81/99"):
    assert c["by_pair"][p] > 0.98
ok(f"OQ22 T1-T4 50 ms base: continuous {100*c['mean_all19']:.1f}% (excl. 0/180 {100*c['mean_excl_0_180']:.1f}%), "
   f"binned {100*b['mean_all19']:.1f}%, 0/180 {100*c['pair_0_180']:.1f}% -> passes (< 90%)")
for n in [ECHO_FREE] + TRAIN_ROOMS + ["HO4"]:
    v = S["rooms"][n]["w50"]["s20"]["continuous_itd+ild"]["mean_all19"]
    assert v < 0.90, (n, v)
    v5 = S["rooms"][n]["w5"]["s20"]
    assert abs(v5["continuous_itd+ild"]["mean_all19"] - 0.815) < 0.004 and abs(v5["binned_itd+ild"]["mean_all19"] - 0.543) < 0.003
ok("every room < 90% at 50 ms; 5 ms baseline reproduces the pilot (81.5% / 54.3%) in every room")

# ---------------------------------------------------------------- 2. HO4 room
ch = json.load(open(RESULTS / "ho4_choice.json"))
assert not set(ch["materials"].values()) & set(common_o.USED_MATERIALS)
from rooms_rt60 import measure  # noqa: E402  (pilot)
m = measure("HO4", 60)
assert abs(m["rt60_500_4k_s"] - ch["rt60_500_4k_s"]) < 1e-9
assert 0.65 <= m["rt60_500_4k_s"] <= 0.8
ok(f"HO4 materials {sorted(set(ch['materials'].values()))} unused in T1-T4/HO1-HO3; RT60 {m['rt60_500_4k_s']:.3f} s re-measured")
d = np.load(ho4_path())
meta = json.loads(str(d["meta_json"]))
assert meta["min_wall_clearance_m"] >= 0.3 and meta["max_image_order_kept"] < pc.EARLY_MAX_ORDER
assert d["rirs"].shape == (N_DIR, N_DIR, 2, WIN110)
for h, s, k in ((0, 0, 0), (7, 13, 55), (21, 30, 199), (39, 19, 101)):
    burst = pc.cell_rng(HO4_SEED_INDEX, h, s).standard_normal((K, pc.BURST))[k]
    hl, hr = d["rirs"][h, s].astype(float)
    xl = np.convolve(burst, hl)
    xr = np.convolve(burst, hr)
    itd, ild5, _ = pc.estimate(xl[:pc.WIN], xr[:pc.WIN])
    st = pc.detect_onset(xl[:pc.WIN], xr[:pc.WIN])
    n50 = int(0.05 * FS)
    ild50 = 10 * np.log10(np.sum(xl[st:st + n50] ** 2) / np.sum(xr[st:st + n50] ** 2))
    assert abs(itd - d["itd_us"][h, s, k]) < 1e-3 and abs(ild5 - d["ild_db"][h, s, k]) < 1e-4
    assert abs(ild50 - d["ild_w50"][h, s, k]) < 1e-4
ok(f"clearance {meta['min_wall_clearance_m']:.2f} m, max image order {meta['max_image_order_kept']} < 30, "
   "4 cells recomputed independently (ITD, 5 ms and 50 ms ILD)")

# ---------------------------------------------------------------- 3. AT6
import analyze_ho4 as Z  # noqa: E402

a6 = Z.at6_itd(d["itd_us"], load_itd(ECHO_FREE))
assert a6["passes"] and a6["cells_within_1_sample_pct"] >= 95 and a6["cells_wrong_side_gt_1_sample"] == 0
a6l = Z.at6_ild(d["ild_w50"])
assert a6l["passes"] and a6l["cells_correct_side_pct"] >= 99
ok(f"AT6 ITD {a6['cells_within_1_sample_pct']:.1f}% within 1 sample (max {a6['max_cell_dev_us']:.1f} us), 0 wrong side; "
   f"AT6 ILD 50 ms {a6l['cells_correct_side_pct']:.2f}% correct side, failures {a6l['failing_dirs_deg_cells']}")
sh = Z.ild_shape(d["ild_w50"], load_ild(ECHO_FREE, "w50"))
T = json.load(open(RESULTS / "ho4_tables.json"))
assert abs(sh["ild_at90_db"] - T["rooms"]["HO4"]["w50"]["shape"]["ild_at90_db"]) < 1e-9
assert sh["ild_at90_db"] < T["rooms"]["T4"]["w50"]["shape"]["ild_at90_db"]

# ---------------------------------------------------------------- 4. one rule
from scaffold import harness  # noqa: E402
from scaffold.baselines import BothCuesTiebreakRule, CheckRule  # noqa: E402
from scaffold.env import SoundEnv, TableFrontEnd  # noqa: E402

fe = TableFrontEnd({"HO4": (d["itd_us"], d["ild_w50"])})
R = json.load(open(RESULTS / "rules_summary.json"))
env = SoundEnv(fe, ["HO4"], sigma_itd_us=80, sigma_ild_db=0.025 * 80, seed=0, eval_seed=20261116)
for rule in (CheckRule(2), BothCuesTiebreakRule(1.0, 1)):
    v = harness.evaluate(env, rule, "test", 40000)["return_1000"]
    assert v == R["cells"]["HO4|80"][rule.name]["return_1000"], (rule.name, v)
    ok(f"rule {rule.name} on HO4 at sigma 80: {v:.2f} reproduced")

# ---------------------------------------------------------------- 5. one learner
from scaffold.seeding import agent_rng  # noqa: E402
from scaffold.states import make_state_builder  # noqa: E402
from throwaway_algorithms.tabular_td import TabularTD  # noqa: E402

name = "main_BI_w50_sarsa_s80_seed0"
J = json.load(open(CACHE / "learn" / f"{name}.json"))
q = np.load(CACHE / "learn" / f"{name}.npz")["q"]
agent = TabularTD(make_state_builder("BI", 1.0), "sarsa", agent_rng(0), alpha_start=0.01, alpha_end=0.001,
                  eps_start=0.1, eps_end=0.01, q_init=1000.0, decay_episodes=200000)
agent.Q = [list(map(float, row)) for row in q]
env = SoundEnv(fe, ["HO4"], sigma_itd_us=80, sigma_ild_db=2.0, seed=0, eval_seed=20261116)
v = harness.evaluate(env, agent, "test", 40000)["return_1000"]
assert v == J["final"]["HO4"]["return_1000"], v
prev = json.load(open(WIN_CACHE / "learn" / f"{name}.json"))
assert np.abs(q - np.array(prev["q_table"])).max() <= 0.0005 + 1e-9
assert abs(J["final"]["T4"]["return_1000"] - prev["final"]["T4"]["return_1000"]) < 1e-9
ok(f"learner {name}: HO4 {v:.2f} re-scored from the full-precision Q; T4 {J['final']['T4']['return_1000']:.2f} "
   "equals the ILD window spike's; Q within 0.0005 of its rounded table")
L = json.load(open(RESULTS / "learning_summary.json"))
assert L["repro"]["max_abs_diff_T4"] < 1e-9 and L["repro"]["max_abs_diff_echo_free"] < 1e-9
print(f"all checks passed in {time.perf_counter() - T0:.0f} s")
