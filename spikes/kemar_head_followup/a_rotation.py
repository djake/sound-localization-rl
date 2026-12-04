"""Part A: does a rotating head work?

1. Echo-free (max_order=0) ITD table for all 40 headings x 40 sources, for the
   head and for point mics. Check AT4 (depends only on relative direction),
   and the sign (source on the left -> positive ITD) at every heading.
2. AT5: compare against ITD computed from the raw KEMAR impulse responses at
   the nearest measured direction.
3. Standard data path: pyroomacoustics' own SOFA download vs. the slab reader.

Writes a_rotation.json. About 30 s (plus ~45 s the first time, for the SOFA download).
"""
import json
import time

from scipy.signal import fftconvolve

from common import *  # noqa: F401,F403

N_BURSTS = 5
rng = np.random.default_rng(138)
BURSTS = rng.standard_normal((N_BURSTS, BURST))


def readings(hl, hr, max_tau_us):
    out = []
    for s in BURSTS:
        x = [np.pad(fftconvolve(s, h), (0, WIN))[:WIN] for h in (hl, hr)]
        out.append(gcc_phat(x[0], x[1], FS, max_tau_us))
    return np.array(out)


def echo_free_table(model, hrtf=None, rot_sign=+1):
    """(40, 40) mean ITD in us, indexed [heading_idx][source_idx]; also scatter."""
    lag = LAG_HEAD_US if model == "head" else LAG_POINTS_US
    mean = np.zeros((N_DIR, N_DIR))
    spread = np.zeros((N_DIR, N_DIR))
    for h in range(N_DIR):
        room = build_room(model, 0, (rot_sign * h) % N_DIR, hrtf=hrtf)
        room.compute_rir()
        for s in range(N_DIR):
            r = readings(room.rir[0][s], room.rir[1][s], lag)
            mean[h, s] = r.mean()
            spread[h, s] = r.max() - r.min()
    return mean, spread


def by_relative(table):
    """(40 relative directions, 40 headings): table[h][(h + k) % 40]."""
    return np.array([[table[h, (h + k) % N_DIR] for h in range(N_DIR)] for k in range(N_DIR)])


def at4_and_sign(table):
    rel = by_relative(table)
    worst = float((rel.max(1) - rel.min(1)).max())
    left = rel[1:20]    # relative direction 9..171 deg: source on the left
    right = rel[21:40]  # 189..351 deg: source on the right
    return {
        "at4_largest_disagreement_us": worst,
        "at4_pass_2us": bool(worst <= 2.0),
        "left_min_us": float(left.min()),
        "right_max_us": float(right.max()),
        "sign_ok_every_heading": bool((left > 0).all() and (right < 0).all()),
        "front_back_abs_max_us": float(np.abs(rel[[0, 20]]).max()),
        "by_relative_direction_us": rel.mean(1).round(2).tolist(),
    }


def raw_kemar_itd(hrtf):
    """ITD per relative direction, straight from the measured impulse responses."""
    az = np.rad2deg(hrtf.source_locs[0])
    col = np.rad2deg(hrtf.source_locs[1])
    cart = np.stack([np.sin(np.deg2rad(col)) * np.cos(np.deg2rad(az)),
                     np.sin(np.deg2rad(col)) * np.sin(np.deg2rad(az)),
                     np.cos(np.deg2rad(col))], axis=1)
    ir = hrtf.impulse_responses
    direct, burst, offset = [], [], []
    for k in range(N_DIR):
        a = np.deg2rad(AZ[k])
        want = np.array([np.cos(a), np.sin(a), 0.0])
        i = int(np.argmax(cart @ want))  # nearest measured direction (largest cosine)
        gap = np.rad2deg(np.arccos(np.clip(cart[i] @ want, -1, 1)))
        offset.append(float(gap))
        direct.append(gcc_phat(ir[i, 0], ir[i, 1], FS, LAG_HEAD_US))
        burst.append(readings(ir[i, 0], ir[i, 1], LAG_HEAD_US).mean())
    return np.array(direct), np.array(burst), np.array(offset)


if __name__ == "__main__":
    out = {"n_bursts_per_cell": N_BURSTS}
    t0 = time.perf_counter()
    hrtf = load_hrtf("slab")
    out["t_load_slab_s"] = time.perf_counter() - t0

    # --- 1. rotation -------------------------------------------------------
    t0 = time.perf_counter()
    head, head_spread = echo_free_table("head", hrtf)
    out["t_head_echo_free_table_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    points, points_spread = echo_free_table("points")
    out["t_points_echo_free_table_s"] = time.perf_counter() - t0
    out["head"] = at4_and_sign(head)
    out["head"]["burst_to_burst_range_max_us"] = float(head_spread.max())
    out["points"] = at4_and_sign(points)
    formula = LAG_POINTS_US * np.sin(np.deg2rad(AZ))
    out["points"]["at1_largest_error_vs_formula_us"] = float(
        np.abs(by_relative(points) - formula[:, None]).max())
    np.save(OUT / "a_echo_free_head_table_us.npy", head.astype(np.float32))
    np.save(OUT / "a_echo_free_points_table_us.npy", points.astype(np.float32))

    # what the wrong rotation direction would look like (for the record)
    wrong, _ = echo_free_table("head", hrtf, rot_sign=-1)
    out["head_rotated_the_wrong_way"] = {
        k: v for k, v in at4_and_sign(wrong).items() if k != "by_relative_direction_us"}

    # --- 2. AT5: against the raw KEMAR data --------------------------------
    direct, burst, offset = raw_kemar_itd(hrtf)
    rel = by_relative(head)
    for name, ref in (("raw_ir_direct", direct), ("raw_ir_with_bursts", burst)):
        d = np.abs(rel - ref[:, None])
        out[f"at5_vs_{name}"] = {
            "largest_us": float(d.max()),
            "median_us": float(np.median(d)),
            "mean_us": float(d.mean()),
            "pass_1_sample": bool(d.max() <= SAMPLE_US),
            "per_relative_direction_us": d.max(1).round(2).tolist(),
        }
    out["raw_kemar_itd_us"] = direct.round(2).tolist()
    out["nearest_measured_direction_offset_deg_max"] = float(offset.max())
    out["head_itd_max_us"] = float(np.abs(rel).max())
    out["head_itd_max_at_deg"] = float(AZ[int(np.argmax(rel.mean(1)))])
    out["head_step_from_center_us"] = float(rel.mean(1)[1])
    out["head_mirror_pair_diff_us"] = {
        f"{int(AZ[k])}_vs_{int(AZ[20 - k])}": float(rel.mean(1)[k] - rel.mean(1)[20 - k])
        for k in range(1, 10)}

    # --- 3. standard data path ---------------------------------------------
    try:
        t0 = time.perf_counter()
        sofa = load_hrtf("sofa")
        out["sofa"] = {"works": True, "t_load_s": time.perf_counter() - t0,
                       "shape": list(sofa.impulse_responses.shape),
                       "slab_shape": list(hrtf.impulse_responses.shape)}
        # same directions, same order?
        ang = float(np.abs(np.rad2deg(sofa.source_locs[:2]) - np.rad2deg(hrtf.source_locs[:2])).max())
        out["sofa"]["largest_direction_difference_deg"] = ang
        n = min(sofa.impulse_responses.shape[-1], hrtf.impulse_responses.shape[-1])
        out["sofa"]["largest_ir_difference"] = float(
            np.abs(sofa.impulse_responses[..., :n] - hrtf.impulse_responses[..., :n]).max())
        out["sofa"]["ir_peak"] = float(np.abs(hrtf.impulse_responses).max())
        sofa_table = np.zeros(N_DIR)
        room = build_room("head", 0, 0, hrtf=sofa)
        room.compute_rir()
        for s in range(N_DIR):
            sofa_table[s] = readings(room.rir[0][s], room.rir[1][s], LAG_HEAD_US).mean()
        d = np.abs(sofa_table - head[0])
        out["sofa"]["itd_largest_difference_vs_slab_us"] = float(d.max())
        out["sofa"]["itd_us_heading0"] = sofa_table.round(2).tolist()

        # Independent AT5 check: the SOFA file read directly with netCDF4, at its
        # native 44.1 kHz, no resampling, no pyroomacoustics lookup.
        import netCDF4
        ds = netCDF4.Dataset(str(CACHE / "sofa" / "mit_kemar_normal_pinna.sofa"))
        sp = np.array(ds.variables["SourcePosition"][:])  # az deg, el deg, m
        ir0 = np.array(ds.variables["Data.IR"][:])  # (710, 2, 512): receiver 0 = left (+y)
        fs0 = float(np.array(ds.variables["Data.SamplingRate"][:]).ravel()[0])
        hz = np.where(np.abs(sp[:, 1]) < 0.5)[0]
        native = np.zeros(N_DIR)
        for k in range(N_DIR):
            i = hz[np.argmin(np.abs(((sp[hz, 0] - AZ[k] + 180) % 360) - 180))]
            native[k] = gcc_phat(ir0[i, 0], ir0[i, 1], fs0, LAG_HEAD_US)
        d = np.abs(rel - native[:, None])
        out["at5_vs_native_44k1_sofa"] = {
            "largest_us": float(d.max()), "median_us": float(np.median(d)),
            "pass_1_sample": bool(d.max() <= SAMPLE_US),
            "per_relative_direction_us": d.max(1).round(2).tolist()}
    except Exception as exc:  # report and carry on with slab
        out["sofa"] = {"works": False, "error": repr(exc)}

    json.dump(out, open(OUT / "a_rotation.json", "w"), indent=1)
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, {kk: vv for kk, vv in v.items() if not isinstance(vv, list)})
        elif not isinstance(v, list):
            print(k, v)
