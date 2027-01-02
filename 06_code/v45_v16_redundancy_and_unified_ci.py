# -*- coding: utf-8 -*-
"""v45 Unified 5,000-draw paired both-cohort bootstrap & Predictive Redundancy Decomposition for Manuscript v16.

Eliminates minor bootstrap-seed discrepancies across Tables 1-3 & S3b by running ONE canonical
5,000-draw paired both-cohort bootstrap (same participant resampling indices across all durations,
models, Q^2 estimates, Shapley terms, nested spectral recovery R, and commonality-style
predictive redundancy decomposition 1 - U_P).

Also verifies the exact constructive-proof inequality:
    C_B^2 - C_A^2 = [4(|c_a|^2 - |c_b|^2) + |c_a - c_b|^2] / 16
on real EEG epochs.
"""
import os
import sys
import time
import numpy as np
import pandas as pd

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ_ROOT = V13_ROOT if os.path.isdir(os.path.join(V13_ROOT, "code")) else os.path.dirname(V13_ROOT)
RES_PROJ = os.environ.get(
    "EEG_RESULTS_DIR",
    os.path.join(PROJ_ROOT, "results") if os.path.isdir(os.path.join(PROJ_ROOT, "results"))
    else os.path.join(V13_ROOT, "04_results"),
)
RES_V13 = os.path.join(V13_ROOT, "04_results")

DURS = [4, 8, 16, 32, 48]
B_BOOT = 5000
SEED = 42


def save_csv(df, name):
    for d in dict.fromkeys([RES_V13, RES_PROJ]):
        df.to_csv(os.path.join(d, name), index=False)
    print(f"Saved {name} ({len(df)} rows)", flush=True)


def pivot_by_dur(df, ds, cols):
    """Return dict dur -> array (N, 2) for each col in cols, aligned by sorted subject."""
    sub_df = df[df.dataset == ds]
    subs = sorted(sub_df["subject"].astype(str).unique())
    out = {}
    for dur in DURS:
        dsub = sub_df[sub_df.duration_s == dur]
        arrs = {}
        for c in cols:
            piv = dsub.pivot(index="subject", columns="channel", values=c).loc[subs, ["O1", "O2"]].to_numpy(dtype=float)
            arrs[c] = piv
        out[dur] = arrs
    return subs, out


def fit_eval_batch(Xtr_list, ytr, Xte_list, yte):
    """Fast 2-channel OLS fit on tr and evaluation on te.
    Xtr_list: list of (Ntr, 2) arrays; ytr: (Ntr, 2)
    Returns scalar mean 2-ch MSE on te, and Q^2 vs train-channel mean.
    """
    n_tr = ytr.shape[0]
    n_te = yte.shape[0]
    k = len(Xtr_list) + 1
    mse_ch = 0.0
    base_ch = 0.0
    for ch in range(2):
        A = np.empty((n_tr, k), dtype=float)
        A[:, 0] = 1.0
        for j, arr in enumerate(Xtr_list):
            A[:, j + 1] = arr[:, ch]
        b = ytr[:, ch]
        # Normal equations (k <= 4, fast and numerically stable)
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
        Ate = np.empty((n_te, k), dtype=float)
        Ate[:, 0] = 1.0
        for j, arr in enumerate(Xte_list):
            Ate[:, j + 1] = arr[:, ch]
        pred = Ate @ coef
        mse_ch += np.mean((yte[:, ch] - pred) ** 2)
        mu_tr = np.mean(b)
        base_ch += np.mean((yte[:, ch] - mu_tr) ** 2)
    mse = 0.5 * mse_ch
    q2 = 1.0 - mse_ch / base_ch
    return mse, q2


def eval_direction(tr, te):
    """Evaluate all models for one (train -> test) direction at one duration."""
    ytr, yte = tr["Y_n"], te["Y_n"]
    specs = {
        "P": ["P_n"],
        "S": ["S_n"],
        "M": ["A_M"],
        "W": ["A_W"],
        "L": ["A_log"],
        "N": ["A_N"],
        "E": ["A_E"],
        "Mag": ["A_mag"],
        "MP": ["A_M", "P_n"],
        "WP": ["A_W", "P_n"],
        "LP": ["A_log", "P_n"],
        "NP": ["A_N", "P_n"],
        "EP": ["A_E", "P_n"],
        "MagP": ["A_mag", "P_n"],
        "MN": ["A_M", "A_N"],
        "ME": ["A_M", "A_E"],
        "MNP": ["A_M", "A_N", "P_n"],
        "MEP": ["A_M", "A_E", "P_n"],
        "ES": ["A_E", "S_n"],
    }
    mse = {}
    q2 = {}
    for name, fs in specs.items():
        m, q = fit_eval_batch([tr[f] for f in fs], ytr, [te[f] for f in fs], yte)
        mse[name] = m
        q2[name] = q
    return mse, q2


def compute_metrics_from_two_dirs(mse_td2do, q2_td2do, mse_do2td, q2_do2td):
    """Compute averaged bidirectional metrics at one duration."""
    out = {}
    # Direction-specific Q^2 and gains
    for tag, m, q in [("TD2DO", mse_td2do, q2_td2do), ("DO2TD", mse_do2td, q2_do2td)]:
        out[f"Q2_P_{tag}"] = q["P"]
        out[f"Q2_S_{tag}"] = q["S"]
        out[f"Q2_E_{tag}"] = q["E"]
        out[f"Q2_N_{tag}"] = q["N"]
        out[f"Q2_M_{tag}"] = q["M"]
        out[f"G_P_to_S_{tag}"] = 1.0 - m["S"] / m["P"]
        out[f"G_P_to_E_{tag}"] = 1.0 - m["E"] / m["P"]
        out[f"G_M_{tag}"] = 1.0 - m["MP"] / m["M"]
        out[f"G_E_{tag}"] = 1.0 - m["EP"] / m["E"]
        out[f"Delta_ME_{tag}"] = out[f"G_M_{tag}"] - out[f"G_E_{tag}"]

    def avg_gain(num_k, den_k):
        g1 = 1.0 - mse_td2do[num_k] / mse_td2do[den_k]
        g2 = 1.0 - mse_do2td[num_k] / mse_do2td[den_k]
        return 0.5 * (g1 + g2)

    def avg_rel(k):
        return 50.0 * (mse_td2do[k] / mse_td2do["P"] + mse_do2td[k] / mse_do2td["P"])

    # Average Q^2
    for k in ["P", "S", "M", "N", "E"]:
        out[f"Q2_{k}"] = 0.5 * (q2_td2do[k] + q2_do2td[k])

    # Relative MSE (P = 100)
    for k in ["P", "S", "M", "W", "L", "N", "E", "Mag", "MP", "MN", "ME", "MNP", "MEP", "EP", "NP"]:
        out[f"RelMSE_{k}"] = avg_rel(k)

    # Direct prediction gains over P
    for k in ["S", "M", "W", "L", "N", "E", "Mag"]:
        out[f"G_P_to_{k}"] = avg_gain(k, "P")
    out["G_S_to_E"] = avg_gain("E", "S")
    out["G_M_to_N"] = avg_gain("N", "M")
    out["G_M_to_E"] = avg_gain("E", "M")
    out["G_N_to_E"] = avg_gain("E", "N")

    # Incremental phase gains
    out["G_M"] = avg_gain("MP", "M")
    out["G_W"] = avg_gain("WP", "W")
    out["G_L"] = avg_gain("LP", "L")
    out["G_N"] = avg_gain("NP", "N")
    out["G_E"] = avg_gain("EP", "E")
    out["G_Mag"] = avg_gain("MagP", "Mag")
    out["G_E_to_ES"] = avg_gain("ES", "E")

    # 2x2 Shapley decomposition (exact average across both orderings)
    out["Delta_tot"] = out["G_M"] - out["G_E"]
    out["D_weight"] = 0.5 * ((out["G_M"] - out["G_N"]) + (out["G_W"] - out["G_E"]))
    out["D_nonlinear"] = 0.5 * ((out["G_M"] - out["G_W"]) + (out["G_N"] - out["G_E"]))
    out["I_int"] = (out["G_M"] - out["G_W"]) - (out["G_N"] - out["G_E"])

    # Nested spectral recovery on A_M
    out["G_M_to_MN"] = avg_gain("MN", "M")
    out["G_M_to_ME"] = avg_gain("ME", "M")
    out["G_MN_to_MNP"] = avg_gain("MNP", "MN")
    out["G_ME_to_MEP"] = avg_gain("MEP", "ME")
    out["G_MP_to_ME"] = avg_gain("ME", "MP")
    out["G_M_to_MEP"] = avg_gain("MEP", "M")

    # Normalized (P=100) commonality-style Predictive Redundancy Decomposition on top of A_M:
    # Compute direction-wise normalized to P=100, then average both directions.
    def comm_decomp(m, spec_k, mspec_k, mspecp_k):
        rM = 100.0 * m["M"] / m["P"]
        rMP = 100.0 * m["MP"] / m["P"]
        rMS = 100.0 * m[mspec_k] / m["P"]
        rMSP = 100.0 * m[mspecp_k] / m["P"]
        dP = rM - rMP
        dS = rM - rMS
        dTot = rM - rMSP
        uP = rMS - rMSP
        uS = rMP - rMSP
        shared = dP + dS - dTot  # = rM - rMP - rMS + rMSP
        return dP, dS, dTot, shared, uP, uS

    for tag, spec_k, mspec_k, mspecp_k in [("E", "E", "ME", "MEP"), ("N", "N", "MN", "MNP")]:
        c1 = comm_decomp(mse_td2do, spec_k, mspec_k, mspecp_k)
        c2 = comm_decomp(mse_do2td, spec_k, mspec_k, mspecp_k)
        avg_c = [0.5 * (a + b) for a, b in zip(c1, c2)]
        dP, dS, dTot, shared, uP, uS = avg_c
        out[f"Comm_{tag}_dP_rel"] = dP
        out[f"Comm_{tag}_dS_rel"] = dS
        out[f"Comm_{tag}_dTot_rel"] = dTot
        out[f"Comm_{tag}_shared_rel"] = shared
        out[f"Comm_{tag}_uP_rel"] = uP
        out[f"Comm_{tag}_uS_rel"] = uS
        # Recovery ratio R = dS / dP (ratio of averaged normalized drops = exact ratio on RelMSE scale)
        out[f"Recov_R_{tag}"] = dS / dP if abs(dP) > 1e-12 else np.nan
        # Redundancy fraction 1 - U_P = 1 - (R_MS - R_MSP) / (R_M - R_MP) = shared / dP
        out[f"Redund_{tag}"] = shared / dP if abs(dP) > 1e-12 else np.nan
        out[f"UniqueFrac_P_{tag}"] = uP / dP if abs(dP) > 1e-12 else np.nan
        # Also direction-averaged ratio of ratios for cross-check
        r1 = (c1[3] / c1[0]) if abs(c1[0]) > 1e-12 else np.nan
        r2 = (c2[3] / c2[0]) if abs(c2[0]) > 1e-12 else np.nan
        out[f"Redund_{tag}_diravg"] = 0.5 * (r1 + r2)
        rr1 = (c1[1] / c1[0]) if abs(c1[0]) > 1e-12 else np.nan
        rr2 = (c2[1] / c2[0]) if abs(c2[0]) > 1e-12 else np.nan
        out[f"Recov_R_{tag}_diravg"] = 0.5 * (rr1 + rr2)

    return out


def verify_constructive_inequality():
    """Verify C_B^2 - C_A^2 = [4(|c_a|^2 - |c_b|^2) + |c_a - c_b|^2]/16 and check demo & 200 pairs."""
    pairs = pd.read_csv(os.path.join(RES_V13, "V42_EXP_C_CONSTRUCTIVE_PAIRS.csv"))
    pos_frac = (pairs["dC_real"] > 0).mean()
    # Algebraic numerical check on random complex numbers
    rng = np.random.default_rng(123)
    ca = rng.uniform(-1, 1, 10000) + 1j * rng.uniform(-1, 1, 10000)
    cb = rng.uniform(-1, 1, 10000) + 1j * rng.uniform(-1, 1, 10000)
    cA = np.abs(0.5 * ca + 0.5 * cb)
    cB = np.abs(0.75 * ca + 0.25 * cb)
    lhs = cB**2 - cA**2
    rhs = (4.0 * (np.abs(ca)**2 - np.abs(cb)**2) + np.abs(ca - cb)**2) / 16.0
    max_err = np.max(np.abs(lhs - rhs))
    cond = (np.abs(ca) >= np.abs(cb)) & (np.abs(ca - cb) > 1e-12)
    always_gt = np.all(cB[cond] > cA[cond])
    print(f"Constructive algebraic identity max err: {max_err:.2e}; |c_a|>=|c_b|, c_a!=c_b => C_B>C_A: {always_gt}", flush=True)
    print(f"200 real EEG constructive pairs: C_B > C_A in {int((pairs['dC_real'] > 0).sum())}/200 ({100*pos_frac:.1f}%), "
          f"mean dC_real = {pairs['dC_real'].mean():.4f}, median = {pairs['dC_real'].median():.4f}", flush=True)


def main():
    t0 = time.time()
    verify_constructive_inequality()

    df = pd.read_csv(os.path.join(RES_V13, "V36_SHAPLEY_RAW.csv"))
    cols = ["P_n", "Y_n", "S_n", "A_M", "A_W", "A_log", "A_N", "A_E", "A_mag"]
    td_subs, td_data = pivot_by_dur(df, "tdbrain", cols)
    do_subs, do_data = pivot_by_dur(df, "dortmund", cols)
    n_td, n_do = len(td_subs), len(do_subs)
    print(f"Loaded V36_SHAPLEY_RAW: TDBRAIN n={n_td}, Dortmund n={n_do}", flush=True)

    # Point estimates across all 5 durations
    pt_by_dur = {}
    for dur in DURS:
        m1, q1 = eval_direction(td_data[dur], do_data[dur])
        m2, q2 = eval_direction(do_data[dur], td_data[dur])
        pt_by_dur[dur] = compute_metrics_from_two_dirs(m1, q1, m2, q2)

    metric_names = list(pt_by_dur[48].keys())
    pt_pooled_all = {k: float(np.mean([pt_by_dur[d][k] for d in DURS])) for k in metric_names}
    pt_pooled_ge16 = {k: float(np.mean([pt_by_dur[d][k] for d in [16, 32, 48]])) for k in metric_names}

    # Unified 5,000-draw paired both-cohort bootstrap (same indices across all durations & metrics)
    rng = np.random.default_rng(SEED)
    boot_dur = {d: {k: np.empty(B_BOOT, dtype=float) for k in metric_names} for d in DURS}
    boot_all = {k: np.empty(B_BOOT, dtype=float) for k in metric_names}
    boot_ge16 = {k: np.empty(B_BOOT, dtype=float) for k in metric_names}

    print(f"Running unified {B_BOOT}-draw paired both-cohort bootstrap (seed={SEED})...", flush=True)
    for b in range(B_BOOT):
        idx_td = rng.integers(0, n_td, size=n_td)
        idx_do = rng.integers(0, n_do, size=n_do)
        res_d = {}
        for dur in DURS:
            tr_td = {c: td_data[dur][c][idx_td] for c in cols}
            tr_do = {c: do_data[dur][c][idx_do] for c in cols}
            m1, q1 = eval_direction(tr_td, tr_do)
            m2, q2 = eval_direction(tr_do, tr_td)
            res_d[dur] = compute_metrics_from_two_dirs(m1, q1, m2, q2)
            for k in metric_names:
                boot_dur[dur][k][b] = res_d[dur][k]
        for k in metric_names:
            boot_all[k][b] = np.mean([res_d[d][k] for d in DURS])
            boot_ge16[k][b] = np.mean([res_d[d][k] for d in [16, 32, 48]])
        if (b + 1) % 1000 == 0:
            print(f"  completed {b + 1}/{B_BOOT} draws ({time.time() - t0:.1f}s)", flush=True)

    # Assemble unified summary table
    rows = []
    for scope, pt_dict, b_dict in (
        [(f"dur_{d}s", pt_by_dur[d], boot_dur[d]) for d in DURS]
        + [("pooled_all", pt_pooled_all, boot_all), ("pooled_ge16", pt_pooled_ge16, boot_ge16)]
    ):
        for k in metric_names:
            arr = b_dict[k]
            lo, hi = np.nanpercentile(arr, [2.5, 97.5])
            ub95 = np.nanpercentile(arr, 95.0)
            rows.append({
                "scope": scope,
                "metric": k,
                "point": pt_dict[k],
                "ci_lo": lo,
                "ci_hi": hi,
                "ub95": ub95,
                "boot_sd": np.nanstd(arr, ddof=1),
            })
    out_df = pd.DataFrame(rows)
    save_csv(out_df, "V45_UNIFIED_PRIMARY_BOOTSTRAP.csv")

    # One-sided upper-bound tests from the exact same 5,000 draws
    ub_rows = []
    for scope, b_dict in [("dur_48s", boot_dur[48]), ("pooled_all", boot_all)]:
        for m in ["G_E", "G_N", "G_ME_to_MEP"]:
            arr = b_dict[m]
            ub95 = float(np.nanpercentile(arr, 95.0))
            ub975 = float(np.nanpercentile(arr, 97.5))
            for delta in [0.005, 0.01, 0.02, 0.03]:
                ub_rows.append({
                    "scope": scope,
                    "metric": m,
                    "delta_pct": 100.0 * delta,
                    "p_ge_delta": float(np.mean(arr >= delta)),
                    "ub95_pct": 100.0 * ub95,
                    "ub975_pct": 100.0 * ub975,
                })
    save_csv(pd.DataFrame(ub_rows), "V45_UNIFIED_UPPER_BOUNDS.csv")

    # Print key headline numbers for quick verification
    d48 = out_df[out_df.scope == "dur_48s"].set_index("metric")
    dall = out_df[out_df.scope == "pooled_all"].set_index("metric")
    dge16 = out_df[out_df.scope == "pooled_ge16"].set_index("metric")

    print("\n=== KEY UNIFIED v16 NUMBERS (5,000 paired bootstrap, seed=42) ===", flush=True)
    for label, sub, m, scale in [
        ("48s Q2(P) TD->DO", d48, "Q2_P_TD2DO", 1),
        ("48s Q2(S) TD->DO", d48, "Q2_S_TD2DO", 1),
        ("48s Q2(E) TD->DO", d48, "Q2_E_TD2DO", 1),
        ("48s Q2(P) DO->TD", d48, "Q2_P_DO2TD", 1),
        ("48s Q2(S) DO->TD", d48, "Q2_S_DO2TD", 1),
        ("48s Q2(E) DO->TD", d48, "Q2_E_DO2TD", 1),
        ("Pooled P->S (%)", dall, "G_P_to_S", 100),
        ("Pooled P->E (%)", dall, "G_P_to_E", 100),
        ("Pooled S->E (%)", dall, "G_S_to_E", 100),
        ("Pooled E->E+P (%)", dall, "G_E", 100),
        ("Pooled >=16s P->E (%)", dge16, "G_P_to_E", 100),
        ("48s P->E (%)", d48, "G_P_to_E", 100),
        ("48s P->N (%)", d48, "G_P_to_N", 100),
        ("48s P->M (%)", d48, "G_P_to_M", 100),
        ("48s G_M (%)", d48, "G_M", 100),
        ("48s G_W (%)", d48, "G_W", 100),
        ("48s G_L (%)", d48, "G_L", 100),
        ("48s G_N (%)", d48, "G_N", 100),
        ("48s G_E (%)", d48, "G_E", 100),
        ("48s Delta_tot (pp)", d48, "Delta_tot", 100),
        ("48s D_weight (pp)", d48, "D_weight", 100),
        ("48s D_nonlinear (pp)", d48, "D_nonlinear", 100),
        ("48s I_int (pp)", d48, "I_int", 100),
        ("48s G_M->MN (%)", d48, "G_M_to_MN", 100),
        ("48s G_M->ME (%)", d48, "G_M_to_ME", 100),
        ("48s G_ME->MEP (%)", d48, "G_ME_to_MEP", 100),
        ("48s Recov_R_E (ratio)", d48, "Recov_R_E", 100),
        ("48s Recov_R_E_diravg (%)", d48, "Recov_R_E_diravg", 100),
        ("48s Redund_E (1-U_P, %)", d48, "Redund_E", 100),
        ("48s Redund_E_diravg (%)", d48, "Redund_E_diravg", 100),
        ("48s Redund_N (1-U_P, %)", d48, "Redund_N", 100),
        ("48s Shared_E (RelMSE pts)", d48, "Comm_E_shared_rel", 1),
        ("48s Unique_P (RelMSE pts)", d48, "Comm_E_uP_rel", 1),
        ("48s Unique_E (RelMSE pts)", d48, "Comm_E_uS_rel", 1),
        ("48s Total_Joint (RelMSE pts)", d48, "Comm_E_dTot_rel", 1),
        ("48s UniqueFrac_P_E (%)", d48, "UniqueFrac_P_E", 100),
    ]:
        r = sub.loc[m]
        print(f"  {label:28s}: {scale*r['point']:+8.3f}  [{scale*r['ci_lo']:+8.3f}, {scale*r['ci_hi']:+8.3f}]  (ub95={scale*r['ub95']:+7.3f})", flush=True)
    print(f"Done in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
