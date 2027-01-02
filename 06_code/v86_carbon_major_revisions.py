# -*- coding: utf-8 -*-
"""v86 Independent Peer-Review Major Revisions Suite.

Computes three publication-grade analyses addressing the independent adversarial review:
  1. Within-cohort 10-fold CV (20 repeated shuffled partitions) & TDBRAIN clinical/age
     stratified analysis (Healthy, Healthy >=18, All >=18, Pediatric <18, MDD, ADHD)
     plus adult-restricted cross-cohort transfer (TDBRAIN >=18 <-> Dortmund,
     TDBRAIN Healthy >=18 <-> Dortmund).
     -> 04_results/V86_WITHIN_COHORT_AND_STRATIFIED_CV.csv
  2. Duplicate-free two-sample delete-1 jackknife 95% CIs for whole-scalp group-map
     reconstruction (624-cell overall_r, 24-ch spatial_r_all across 5-30 Hz, and
     spatial_r_8_30 across 8-30 Hz) on BOTH original valid target P_B and matched
     4-s circular target P_{B,circ}, plus paired contrasts (A_E - P, A_E - A_M,
     A_E - Robust1f).
     -> 04_results/V86_MAP_RECONSTRUCTION_JACKKNIFE.csv
  3. De-identified public-archive aggregate CSVs for Table S1c (n=40, K=1,000) and
     Figure 2C (200 real-EEG constructive pairs), with subject identifiers stripped
     and replaced by sequential integer indices.
     -> 04_results/V86_ANONYMIZED_TABLE_S1C_HIGH_K.csv
     -> 04_results/V86_ANONYMIZED_FIG2C_CONSTRUCTIVE_PAIRS.csv

Also prints exact subject-channel vs. participant-averaged Equation (2) summary
statistics and exact TDBRAIN metadata provenance counts.
"""
import os
import sys
import numpy as np
import pandas as pd

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ_ROOT = V13_ROOT if os.path.isdir(os.path.join(V13_ROOT, "code")) else os.path.dirname(V13_ROOT)
RES_V13 = os.path.join(V13_ROOT, "04_results")
FREQS = np.arange(5, 31, dtype=float)
SEED = 42


def _ols_mse_2ch(xtr_list, ytr, xte_list, yte):
    """Exact two-channel OLS MSE matching primary occipital pipeline (O1, O2)."""
    n_tr, n_te = ytr.shape[0], yte.shape[0]
    k = len(xtr_list) + 1
    mse_sum = 0.0
    base_sum = 0.0
    for ch in range(2):
        A = np.empty((n_tr, k), dtype=np.float64)
        A[:, 0] = 1.0
        for j, arr in enumerate(xtr_list):
            A[:, j + 1] = arr[:, ch]
        b = ytr[:, ch]
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
        Ate = np.empty((n_te, k), dtype=np.float64)
        Ate[:, 0] = 1.0
        for j, arr in enumerate(xte_list):
            Ate[:, j + 1] = arr[:, ch]
        pred = Ate @ coef
        mse_sum += float(np.sum((yte[:, ch] - pred) ** 2))
        base_sum += float(np.sum((yte[:, ch] - np.mean(b)) ** 2))
    return mse_sum / (2.0 * n_te), base_sum / (2.0 * n_te)


def _eval_fold_metrics(P, M, N, E, Y, tr_idx, te_idx):
    """Compute per-fold sum of squared errors (both channels pooled) on test fold."""
    n_te = len(te_idx)
    rP, r0 = _ols_mse_2ch([P[tr_idx]], Y[tr_idx], [P[te_idx]], Y[te_idx])
    rM, _ = _ols_mse_2ch([M[tr_idx]], Y[tr_idx], [M[te_idx]], Y[te_idx])
    rN, _ = _ols_mse_2ch([N[tr_idx]], Y[tr_idx], [N[te_idx]], Y[te_idx])
    rE, _ = _ols_mse_2ch([E[tr_idx]], Y[tr_idx], [E[te_idx]], Y[te_idx])
    rMP, _ = _ols_mse_2ch([M[tr_idx], P[tr_idx]], Y[tr_idx], [M[te_idx], P[te_idx]], Y[te_idx])
    rNP, _ = _ols_mse_2ch([N[tr_idx], P[tr_idx]], Y[tr_idx], [N[te_idx], P[te_idx]], Y[te_idx])
    rEP, _ = _ols_mse_2ch([E[tr_idx], P[tr_idx]], Y[tr_idx], [E[te_idx], P[te_idx]], Y[te_idx])
    w = float(n_te)
    return np.array([r0, rP, rM, rN, rE, rMP, rNP, rEP]) * w


def _metrics_from_mses(m):
    r0, rP, rM, rN, rE, rMP, rNP, rEP = m
    return dict(
        Q2_P=1.0 - rP / r0,
        Q2_AN=1.0 - rN / r0,
        Q2_AE=1.0 - rE / r0,
        G_P2E=100.0 * (1.0 - rE / rP),
        G_M=100.0 * (1.0 - rMP / rM),
        G_N=100.0 * (1.0 - rNP / rN),
        G_E=100.0 * (1.0 - rEP / rE),
        Delta_G=100.0 * ((1.0 - rMP / rM) - (1.0 - rEP / rE)),
    )


def within_cohort_cv(P, M, N, E, Y, n_folds=10, n_repeats=20, n_boot=2000, seed=SEED):
    """Repeated shuffled K-fold CV with paired participant-level out-of-fold bootstrap CIs."""
    n = Y.shape[0]
    rng = np.random.default_rng(seed)
    # Accumulate out-of-fold predictions per repeat for exact pooled MSE, plus
    # paired subject-level squared-error matrices from the repeated CV predictions.
    se_accum = np.zeros((n, 8), dtype=np.float64)
    # Columns: r0, rP, rM, rN, rE, rMP, rNP, rEP
    for _ in range(n_repeats):
        perm = rng.permutation(n)
        folds = np.array_split(perm, n_folds)
        for fi in range(n_folds):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
            for ch in range(2):
                def _se1(X):
                    mx, my = X[tr, ch].mean(), Y[tr, ch].mean()
                    dx, dy = X[tr, ch] - mx, Y[tr, ch] - my
                    b1 = np.sum(dx * dy) / np.maximum(np.sum(dx * dx), 1e-30)
                    b0 = my - b1 * mx
                    return (Y[te, ch] - (b0 + b1 * X[te, ch])) ** 2

                def _se2(X1, X2):
                    A = np.column_stack([np.ones(len(tr)), X1[tr, ch], X2[tr, ch]])
                    coef = np.linalg.lstsq(A, Y[tr, ch], rcond=None)[0]
                    Ate = np.column_stack([np.ones(len(te)), X1[te, ch], X2[te, ch]])
                    return (Y[te, ch] - Ate @ coef) ** 2

                se_accum[te, 0] += (Y[te, ch] - Y[tr, ch].mean()) ** 2
                se_accum[te, 1] += _se1(P)
                se_accum[te, 2] += _se1(M)
                se_accum[te, 3] += _se1(N)
                se_accum[te, 4] += _se1(E)
                se_accum[te, 5] += _se2(M, P)
                se_accum[te, 6] += _se2(N, P)
                se_accum[te, 7] += _se2(E, P)

    se_subj = se_accum / (2.0 * n_repeats)
    pt = _metrics_from_mses(se_subj.mean(axis=0))

    # Paired bootstrap over out-of-fold participant losses (fixed CV predictions)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_mses = se_subj[idx].mean(axis=1)  # (n_boot, 8)
    b_P2E = 100.0 * (1.0 - boot_mses[:, 4] / boot_mses[:, 1])
    b_GM = 100.0 * (1.0 - boot_mses[:, 5] / boot_mses[:, 2])
    b_GE = 100.0 * (1.0 - boot_mses[:, 7] / boot_mses[:, 4])
    b_dG = b_GM - b_GE
    return dict(
        n_subj=n,
        **pt,
        G_P2E_lo=float(np.percentile(b_P2E, 2.5)),
        G_P2E_hi=float(np.percentile(b_P2E, 97.5)),
        G_E_lo=float(np.percentile(b_GE, 2.5)),
        G_E_hi=float(np.percentile(b_GE, 97.5)),
        Delta_G_lo=float(np.percentile(b_dG, 2.5)),
        Delta_G_hi=float(np.percentile(b_dG, 97.5)),
    )


def cross_cohort_bidir_jk(td_arrs, do_arrs):
    """Bidirectional out-of-cohort OLS transfer with duplicate-free two-sample delete-1 jackknife."""
    td_P, td_M, td_N, td_E, td_Y = td_arrs
    do_P, do_M, do_N, do_E, do_Y = do_arrs
    n_td, n_do = td_Y.shape[0], do_Y.shape[0]

    def _one_dir(xP, xM, xN, xE, ytr, tP, tM, tN, tE, yte):
        rP, r0 = _ols_mse_2ch([xP], ytr, [tP], yte)
        rM, _ = _ols_mse_2ch([xM], ytr, [tM], yte)
        rN, _ = _ols_mse_2ch([xN], ytr, [tN], yte)
        rE, _ = _ols_mse_2ch([xE], ytr, [tE], yte)
        rMP, _ = _ols_mse_2ch([xM, xP], ytr, [tM, tP], yte)
        rNP, _ = _ols_mse_2ch([xN, xP], ytr, [tN, tP], yte)
        rEP, _ = _ols_mse_2ch([xE, xP], ytr, [tE, tP], yte)
        return np.array([
            1.0 - rP / r0,
            1.0 - rN / r0,
            1.0 - rE / r0,
            100.0 * (1.0 - rE / rP),
            100.0 * (1.0 - rMP / rM),
            100.0 * (1.0 - rNP / rN),
            100.0 * (1.0 - rEP / rE),
            100.0 * ((1.0 - rMP / rM) - (1.0 - rEP / rE)),
        ])

    def _bidir(td_i, do_i):
        a = _one_dir(td_P[td_i], td_M[td_i], td_N[td_i], td_E[td_i], td_Y[td_i],
                     do_P[do_i], do_M[do_i], do_N[do_i], do_E[do_i], do_Y[do_i])
        b = _one_dir(do_P[do_i], do_M[do_i], do_N[do_i], do_E[do_i], do_Y[do_i],
                     td_P[td_i], td_M[td_i], td_N[td_i], td_E[td_i], td_Y[td_i])
        return 0.5 * (a + b)

    all_td = np.arange(n_td)
    all_do = np.arange(n_do)
    pt = _bidir(all_td, all_do)

    jk_td = np.empty((n_td, 8), dtype=np.float64)
    for i in range(n_td):
        jk_td[i] = _bidir(np.delete(all_td, i), all_do)
    jk_do = np.empty((n_do, 8), dtype=np.float64)
    for j in range(n_do):
        jk_do[j] = _bidir(all_td, np.delete(all_do, j))

    var_td = (n_td - 1.0) / n_td * np.sum((jk_td - jk_td.mean(axis=0)) ** 2, axis=0)
    var_do = (n_do - 1.0) / n_do * np.sum((jk_do - jk_do.mean(axis=0)) ** 2, axis=0)
    se = np.sqrt(var_td + var_do)

    return dict(
        n_subj=n_td + n_do,
        Q2_P=float(pt[0]), Q2_AN=float(pt[1]), Q2_AE=float(pt[2]),
        G_P2E=float(pt[3]), G_P2E_lo=float(pt[3] - 1.96 * se[3]), G_P2E_hi=float(pt[3] + 1.96 * se[3]),
        G_M=float(pt[4]), G_N=float(pt[5]),
        G_E=float(pt[6]), G_E_lo=float(pt[6] - 1.96 * se[6]), G_E_hi=float(pt[6] + 1.96 * se[6]),
        Delta_G=float(pt[7]), Delta_G_lo=float(pt[7] - 1.96 * se[7]), Delta_G_hi=float(pt[7] + 1.96 * se[7]),
    )


def _pivot_48s(df, ds):
    sub = df[(df.dataset == ds) & (df.n_epochs == 12)].copy()
    subs = sorted(sub["subject"].astype(str).unique())
    ch_map = {"O1": 0, "O2": 1}
    idx_map = {s: i for i, s in enumerate(subs)}
    n = len(subs)
    out = {k: np.empty((n, 2), dtype=np.float64) for k in ["P_n", "A_M", "A_N", "A_E", "Y_n"]}
    for _, r in sub.iterrows():
        i = idx_map[str(r["subject"])]
        c = ch_map[str(r["channel"])]
        for k in out:
            out[k][i, c] = float(r[k])
    return subs, out["P_n"], out["A_M"], out["A_N"], out["A_E"], out["Y_n"]


def run_part_a_within_and_stratified():
    print("\n=== [A] Within-Cohort 10-Fold CV, TDBRAIN Stratification & Eq. (2) Unit Check ===", flush=True)
    df = pd.read_csv(os.path.join(RES_V13, "V36_SHAPLEY_RAW.csv"))

    # Exact Eq. (2) subject-channel vs participant-averaged summary check
    r48 = df[df.n_epochs == 12].copy()
    r48["dA_emp"] = r48["A_M"] - r48["A_N"]
    for ds in ("tdbrain", "dortmund"):
        sub = r48[r48.dataset == ds]
        p_pos_ch = 100.0 * (sub["corr_E_absrho"] > 0).mean()
        r_es_ch = float(sub["corr_E_absrho"].mean())
        am_gt_ch = 100.0 * (sub["dA_emp"] > 0).mean()
        rtay_ch = float(np.corrcoef(sub["dA_emp"], sub["dA_taylor_F1p"])[0, 1])
        grp = sub.groupby("subject")[["corr_E_absrho", "dA_emp", "dA_taylor_F1p"]].mean()
        p_pos_sub = 100.0 * (grp["corr_E_absrho"] > 0).mean()
        n_pos_sub = int((grp["corr_E_absrho"] > 0).sum())
        r_es_sub = float(grp["corr_E_absrho"].mean())
        am_gt_sub = 100.0 * (grp["dA_emp"] > 0).mean()
        n_am_sub = int((grp["dA_emp"] > 0).sum())
        rtay_sub = float(np.corrcoef(grp["dA_emp"], grp["dA_taylor_F1p"])[0, 1])
        print(f"  Eq.(2) {ds:8s} | ch-series (n={len(sub)}): corr>0={p_pos_ch:.1f}% (mean={r_es_ch:.3f}), AM>AN={am_gt_ch:.1f}%, Taylor r={rtay_ch:.4f}", flush=True)
        print(f"  Eq.(2) {ds:8s} | participant (n={len(grp)}): corr>0={p_pos_sub:.1f}% ({n_pos_sub}/{len(grp)}, mean={r_es_sub:.3f}), AM>AN={am_gt_sub:.1f}% ({n_am_sub}/{len(grp)}), Taylor r={rtay_sub:.4f}", flush=True)

    td_subs, td_P, td_M, td_N, td_E, td_Y = _pivot_48s(df, "tdbrain")
    do_subs, do_P, do_M, do_N, do_E, do_Y = _pivot_48s(df, "dortmund")

    xl_path = os.environ.get("TDBRAIN_PARTICIPANTS_XLSX", os.path.join(PROJ_ROOT, "data", "TDBRAIN_participants_V3.1.xlsx"))
    if not os.path.exists(xl_path):
        raise FileNotFoundError(f"Set TDBRAIN_PARTICIPANTS_XLSX env var (not found: {xl_path})")
    xl = pd.read_excel(xl_path)
    n_meta_uniq = int(xl["TDBRAIN_ID"].nunique())
    ind_all = xl.drop_duplicates("TDBRAIN_ID")["indication"].astype(str).str.strip()
    n_3dx_uniq = int(ind_all.isin(["MDD", "HEALTHY", "ADHD"]).sum())
    print(f"  TDBRAIN xlsx provenance: {n_meta_uniq} unique IDs in metadata, {n_3dx_uniq} unique MDD/HEALTHY/ADHD IDs", flush=True)

    xl_u = xl.drop_duplicates("TDBRAIN_ID").set_index("TDBRAIN_ID").loc[td_subs]
    td_ind = xl_u["indication"].astype(str).str.strip().to_numpy()
    td_age = xl_u["age"].to_numpy(dtype=float)

    def _mask_row(label, mask):
        res = within_cohort_cv(td_P[mask], td_M[mask], td_N[mask], td_E[mask], td_Y[mask])
        return dict(scope=label, **res)

    rows = [
        dict(scope="TDBRAIN_All_WithinCV", **within_cohort_cv(td_P, td_M, td_N, td_E, td_Y)),
        dict(scope="Dortmund_All_WithinCV", **within_cohort_cv(do_P, do_M, do_N, do_E, do_Y)),
        _mask_row("TDBRAIN_Healthy_WithinCV", td_ind == "HEALTHY"),
        _mask_row("TDBRAIN_Healthy_Adult_ge18_WithinCV", (td_ind == "HEALTHY") & (td_age >= 18.0)),
        _mask_row("TDBRAIN_All_Adult_ge18_WithinCV", td_age >= 18.0),
        _mask_row("TDBRAIN_Pediatric_lt18_WithinCV", td_age < 18.0),
        _mask_row("TDBRAIN_MDD_WithinCV", td_ind == "MDD"),
        _mask_row("TDBRAIN_ADHD_WithinCV", td_ind == "ADHD"),
    ]
    m_adult = td_age >= 18.0
    m_h_adult = (td_ind == "HEALTHY") & (td_age >= 18.0)
    rows.append(dict(scope="CrossCohort_TDBRAIN_Adult_ge18_vs_Dortmund",
                     **cross_cohort_bidir_jk((td_P[m_adult], td_M[m_adult], td_N[m_adult], td_E[m_adult], td_Y[m_adult]),
                                             (do_P, do_M, do_N, do_E, do_Y))))
    rows.append(dict(scope="CrossCohort_TDBRAIN_HealthyAdult_vs_Dortmund",
                     **cross_cohort_bidir_jk((td_P[m_h_adult], td_M[m_h_adult], td_N[m_h_adult], td_E[m_h_adult], td_Y[m_h_adult]),
                                             (do_P, do_M, do_N, do_E, do_Y))))

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(RES_V13, "V86_WITHIN_COHORT_AND_STRATIFIED_CV.csv")
    out_df.to_csv(out_path, index=False)
    print(out_df[["scope", "n_subj", "Q2_P", "Q2_AE", "G_P2E", "G_M", "G_N", "G_E", "G_E_lo", "G_E_hi", "Delta_G"]].to_string(index=False), flush=True)
    print(f"Saved {out_path}", flush=True)


def compute_peak_excluded_and_robust_1f(logP):
    """Exact copy of v71_v24_audits_and_idiosyncratic_maps.compute_peak_excluded_and_robust_1f."""
    lf = np.log10(FREQS)
    X_all = np.column_stack([np.ones_like(lf), lf])
    mask_no_alpha = (FREQS <= 6.0) | (FREQS >= 15.0)
    pinv_m = np.linalg.pinv(X_all[mask_no_alpha])
    coef_excl = logP[:, :, mask_no_alpha] @ pinv_m.T
    peak_excl_resid = logP - (coef_excl @ X_all.T)

    N, C, F = logP.shape
    Y = logP.reshape(N * C, F)
    w = np.ones_like(Y)
    for _ in range(8):
        sw = w.sum(axis=1)
        sx = (w * lf).sum(axis=1)
        sy = (w * Y).sum(axis=1)
        sxx = (w * lf * lf).sum(axis=1)
        sxy = (w * lf * Y).sum(axis=1)
        det = np.maximum(sw * sxx - sx * sx, 1e-30)
        b1 = (sw * sxy - sx * sy) / det
        b0 = (sy - b1 * sx) / np.maximum(sw, 1e-30)
        resid = Y - (b0[:, None] + b1[:, None] * lf[None, :])
        mad = np.median(np.abs(resid - np.median(resid, axis=1, keepdims=True)), axis=1, keepdims=True)
        scale = np.maximum(1.4826 * mad, 1e-4)
        z = resid / scale
        w = np.where(z > 0.5, 1.0 / (1.0 + (2.0 * (z - 0.5)) ** 2), np.where(z < -2.0, 2.0 / np.abs(z), 1.0))
    aper_rob = (b0[:, None] + b1[:, None] * lf[None, :]).reshape(N, C, F)
    return peak_excl_resid, logP - aper_rob


def _corr_624_and_spatial(A, B):
    """Return (overall_r_624, spatial_r_5_30, spatial_r_8_30) for two (24, 26) group-mean maps."""
    af, bf = A.ravel(), B.ravel()
    a0, b0 = af - af.mean(), bf - bf.mean()
    ovr = float(np.sum(a0 * b0) / np.maximum(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)), 1e-30))
    # Per-frequency 24-ch spatial correlation
    Am = A - A.mean(axis=0, keepdims=True)
    Bm = B - B.mean(axis=0, keepdims=True)
    num = np.sum(Am * Bm, axis=0)
    den = np.sqrt(np.sum(Am * Am, axis=0) * np.sum(Bm * Bm, axis=0))
    sp = np.where(den > 1e-30, num / np.maximum(den, 1e-30), np.nan)
    return np.array([ovr, float(np.nanmean(sp)), float(np.nanmean(sp[FREQS >= 8.0]))])


def _group_map_jk(pred_td, pred_do, y_td, y_do):
    """Exact O(N) vectorized two-sample delete-1 jackknife for bidirectional group-map correlations."""
    n_td, n_do = y_td.shape[0], y_do.shape[0]
    sX_td, sY_td = pred_td.sum(axis=0), y_td.sum(axis=0)
    sX_do, sY_do = pred_do.sum(axis=0), y_do.sum(axis=0)
    mX_td, mY_td = sX_td / n_td, sY_td / n_td
    mX_do, mY_do = sX_do / n_do, sY_do / n_do

    pt = 0.5 * (_corr_624_and_spatial(mX_td, mY_do) + _corr_624_and_spatial(mX_do, mY_td))
    jk_td = np.empty((n_td, 3), dtype=np.float64)
    for i in range(n_td):
        x_i = (sX_td - pred_td[i]) / (n_td - 1.0)
        y_i = (sY_td - y_td[i]) / (n_td - 1.0)
        jk_td[i] = 0.5 * (_corr_624_and_spatial(x_i, mY_do) + _corr_624_and_spatial(mX_do, y_i))
    jk_do = np.empty((n_do, 3), dtype=np.float64)
    for j in range(n_do):
        x_j = (sX_do - pred_do[j]) / (n_do - 1.0)
        y_j = (sY_do - y_do[j]) / (n_do - 1.0)
        jk_do[j] = 0.5 * (_corr_624_and_spatial(mX_td, y_j) + _corr_624_and_spatial(x_j, mY_td))
    return pt, jk_td, jk_do


def run_part_b_map_jackknife():
    print("\n=== [B] Duplicate-Free Two-Sample Delete-1 Jackknife for Group-Map Reconstruction ===", flush=True)
    z63 = np.load(os.path.join(RES_V13, "V63_WHOLE_SCALP_RAW_CACHE.npz"))
    z68 = np.load(os.path.join(RES_V13, "V68_WHOLE_SCALP_POWER_CACHE.npz"))
    z78 = np.load(os.path.join(RES_V13, "V78_WHOLE_SCALP_CIRC_CACHE.npz"))

    lf = np.log10(FREQS)
    X_all = np.column_stack([np.ones_like(lf), lf])
    pinv_all = np.linalg.pinv(X_all)

    def _loglin(logP):
        return logP - (logP @ pinv_all.T) @ X_all.T

    td_pk, td_rob = compute_peak_excluded_and_robust_1f(z68["td_logP"])
    do_pk, do_rob = compute_peak_excluded_and_robust_1f(z68["do_logP"])

    preds = {
        "LogBandPower": (z68["td_logP"], z68["do_logP"]),
        "RelBandPower": (z68["td_relP"], z68["do_relP"]),
        "LogLin1f": (_loglin(z68["td_logP"]), _loglin(z68["do_logP"])),
        "PeakExcl1f": (td_pk, do_pk),
        "Robust1f": (td_rob, do_rob),
        "A_M": (z63["td_M"], z63["do_M"]),
        "A_N": (z63["td_N"], z63["do_N"]),
        "A_E": (z63["td_E"], z63["do_E"]),
    }

    targets = [
        ("Valid_PB", z63["td_Y"], z63["do_Y"], z63["td_P"], z63["do_P"], "Direct_P_A"),
        ("MatchedCirc_PB", z78["td_Yc"], z78["do_Yc"], z78["td_Pc"], z78["do_Pc"], "Direct_P_circ"),
    ]

    rows = []
    for tname, y_td, y_do, p_td, p_do, pname in targets:
        n_td, n_do = y_td.shape[0], y_do.shape[0]
        all_jk = {}
        t_preds = dict(preds)
        t_preds[pname] = (p_td, p_do)
        for name, (xtd, xdo) in t_preds.items():
            pt, jk_td, jk_do = _group_map_jk(xtd, xdo, y_td, y_do)
            all_jk[name] = (pt, jk_td, jk_do)
            v_td = (n_td - 1.0) / n_td * np.sum((jk_td - jk_td.mean(axis=0)) ** 2, axis=0)
            v_do = (n_do - 1.0) / n_do * np.sum((jk_do - jk_do.mean(axis=0)) ** 2, axis=0)
            se = np.sqrt(v_td + v_do)
            rows.append(dict(
                target=tname, item=name, kind="predictor",
                overall_r=float(pt[0]), overall_lo=float(pt[0] - 1.96 * se[0]), overall_hi=float(pt[0] + 1.96 * se[0]),
                spatial_r_all=float(pt[1]), spatial_lo=float(pt[1] - 1.96 * se[1]), spatial_hi=float(pt[1] + 1.96 * se[1]),
                spatial_r_8_30=float(pt[2]), spatial_8_30_lo=float(pt[2] - 1.96 * se[2]), spatial_8_30_hi=float(pt[2] + 1.96 * se[2]),
            ))
        for cname, a, b in [("A_E_minus_P", "A_E", pname), ("A_E_minus_AM", "A_E", "A_M"), ("A_E_minus_Robust1f", "A_E", "Robust1f")]:
            pt = all_jk[a][0] - all_jk[b][0]
            jtd = all_jk[a][1] - all_jk[b][1]
            jdo = all_jk[a][2] - all_jk[b][2]
            v_td = (n_td - 1.0) / n_td * np.sum((jtd - jtd.mean(axis=0)) ** 2, axis=0)
            v_do = (n_do - 1.0) / n_do * np.sum((jdo - jdo.mean(axis=0)) ** 2, axis=0)
            se = np.sqrt(v_td + v_do)
            rows.append(dict(
                target=tname, item=cname, kind="contrast",
                overall_r=float(pt[0]), overall_lo=float(pt[0] - 1.96 * se[0]), overall_hi=float(pt[0] + 1.96 * se[0]),
                spatial_r_all=float(pt[1]), spatial_lo=float(pt[1] - 1.96 * se[1]), spatial_hi=float(pt[1] + 1.96 * se[1]),
                spatial_r_8_30=float(pt[2]), spatial_8_30_lo=float(pt[2] - 1.96 * se[2]), spatial_8_30_hi=float(pt[2] + 1.96 * se[2]),
            ))

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(RES_V13, "V86_MAP_RECONSTRUCTION_JACKKNIFE.csv")
    out_df.to_csv(out_path, index=False)
    print(out_df[["target", "item", "overall_r", "overall_lo", "overall_hi", "spatial_r_all", "spatial_lo", "spatial_hi"]].to_string(index=False), flush=True)
    print(f"Saved {out_path}", flush=True)


def run_part_c_anonymized_archives():
    print("\n=== [C] De-identified Public Archive CSVs (Table S1c & Figure 2C) ===", flush=True)
    hk = pd.read_csv(os.path.join(RES_V13, "V37_HIGH_K_SURROGATE_SEPARATION.csv"))
    hk = hk.sort_values(["duration_s", "dataset", "subject"]).reset_index(drop=True)
    hk["record_index"] = hk.groupby("duration_s").cumcount() + 1
    hk_anon = hk[["record_index", "dataset", "duration_s", "K", "A_E", "abs_E_C", "E_abs_C", "gauss_gap", "mag_bias", "total_gap"]]
    p1 = os.path.join(RES_V13, "V86_ANONYMIZED_TABLE_S1C_HIGH_K.csv")
    hk_anon.to_csv(p1, index=False)
    for d in (4, 48):
        s = hk_anon[hk_anon.duration_s == d]
        r1 = float(np.corrcoef(s["A_E"], s["abs_E_C"])[0, 1])
        r2 = float(np.corrcoef(s["A_E"], s["E_abs_C"])[0, 1])
        print(f"  Table S1c ({d:2d} s, n={len(s)}): r(A_E, |E[C]|)={r1:.4f}, r(A_E, E[|C|])={r2:.4f}", flush=True)

    cp = pd.read_csv(os.path.join(RES_V13, "V42_EXP_C_CONSTRUCTIVE_PAIRS.csv"))
    cp = cp.sort_values(["dataset", "subject"]).reset_index(drop=True)
    cp.insert(0, "pair_index", np.arange(1, len(cp) + 1))
    cp_anon = cp.drop(columns=["subject"])
    p2 = os.path.join(RES_V13, "V86_ANONYMIZED_FIG2C_CONSTRUCTIVE_PAIRS.csv")
    cp_anon.to_csv(p2, index=False)
    print(f"  Figure 2C (n={len(cp_anon)}): C_B>C_A={(cp_anon['dC_real'] > 0).sum()}/{len(cp_anon)}, max rel_psd_err={cp_anon['rel_psd_err'].max():.2e}, mean dC_real={cp_anon['dC_real'].mean():.4f}", flush=True)
    print(f"Saved {p1} and {p2}", flush=True)


def main():
    run_part_a_within_and_stratified()
    run_part_b_map_jackknife()
    run_part_c_anonymized_archives()


if __name__ == "__main__":
    main()
