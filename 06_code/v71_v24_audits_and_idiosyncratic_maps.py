# -*- coding: utf-8 -*-
"""v71 Complete v24 Reviewer Audits & Idiosyncratic Rhythmicity Map Reconstruction.

Executes four surgical, cache-backed analyses directly addressing both v23 reviews:
  1. Whole-scalp 624-cell bootstrap audit (exact v63 seed=42, B=1,000):
     - Quantifies the O(1/n_tr) downward OLS refit bias in raw percentile CIs of G_E
       (explaining why raw percentile 95% CI [0.08, 0.49] has upper bound equal to
       full-sample point estimate +0.49%).
     - Computes exact Efron Bias-Corrected (BC) 95% CIs alongside raw percentile CIs
       for all 5 bands and all 26 frequencies.
  2. Peak-excluded & robust-IRLS 1/f-adjusted log-power benchmarks (using cached
     V68_WHOLE_SCALP_POWER_CACHE.npz):
     - Standard 5-30 Hz log-log OLS ('LogLin1f')
     - Alpha-peak-excluded log-log OLS (fitted on 5-6 Hz & 15-30 Hz, 'PeakExcl1f')
     - Iterative asymmetric-peak-downweighted (IRLS) log-log fit ('Robust1f',
       emulating specparam/FOOOF peak-excluded aperiodic detrending)
     - Re-computes exact cross-cohort group-map correlations with BOTH raw percentile
       and bias-corrected (BC) 95% CIs.
  3. Individual-specific (population-demeaned / idiosyncratic) 624-cell map
     reconstruction across N = 1,176 participants:
     - Out-of-cohort training-mean subtraction: X_tilde = X_te - mu_X_tr, Y_tilde = Y_te - mu_Y_tr
     - Within-cohort test-mean subtraction (eliminating cohort mean offset)
     - Permuted-subject null (mismatched subject pairs within test cohort)
     - Self-vs-other fingerprinting (top-1 identification accuracy & self-minus-other Delta_r)
     - Paired bootstrap comparisons (A_E vs Direct P_A, A_E vs A_M, A_N vs A_M)
  4. Spatial variance across 24 channels at 5-30 Hz (explaining the 14 Hz / 17 Hz
     spatial transition dip) + exact 48-s occipital stress-test 95% CIs from archived CSVs.
"""
import os
import glob
import time
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ_ROOT = V13_ROOT if os.path.isdir(os.path.join(V13_ROOT, "code")) else os.path.dirname(V13_ROOT)
RES_PROJ = os.environ.get(
    "EEG_RESULTS_DIR",
    os.path.join(PROJ_ROOT, "results") if os.path.isdir(os.path.join(PROJ_ROOT, "results"))
    else os.path.join(V13_ROOT, "04_results"),
)
RES_V13 = os.path.join(V13_ROOT, "04_results")

COMMON_CH = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FC3", "FC4", "T7", "C3", "Cz", "C4", "T8",
    "CP3", "CP4", "P7", "P3", "Pz", "P4", "P8",
    "O1", "Oz", "O2",
]
FREQS = np.arange(5, 31, dtype=float)
SEED = 42
B_BOOT = 1000


def bc_ci(point, boot_vals, alpha=0.05):
    """Exact Efron Bias-Corrected (BC) 95% bootstrap confidence interval."""
    b = np.asarray(boot_vals, dtype=np.float64)
    p_less = np.mean(b < point)
    # Guard extreme 0 or 1 to avoid inf
    eps = 0.5 / len(b)
    p_less = np.clip(p_less, eps, 1.0 - eps)
    z0 = norm.ppf(p_less)
    za = norm.ppf(alpha / 2.0)
    zb = norm.ppf(1.0 - alpha / 2.0)
    q_lo = 100.0 * norm.cdf(2.0 * z0 + za)
    q_hi = 100.0 * norm.cdf(2.0 * z0 + zb)
    return float(np.percentile(b, q_lo)), float(np.percentile(b, q_hi)), float(z0)


def corr1d(a, b):
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    den = np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0))
    return float(np.sum(a0 * b0) / den) if den > 1e-30 else np.nan


def batch_ols1_mse(x_tr, y_tr, x_te, y_te):
    """Vectorized 1-predictor OLS (1, x) MSE across trailing shape (..., C, F)."""
    mx = x_tr.mean(axis=0)
    my = y_tr.mean(axis=0)
    dx = x_tr - mx
    dy = y_tr - my
    b1 = (dx * dy).sum(axis=0) / np.maximum((dx * dx).sum(axis=0), 1e-30)
    b0 = my - b1 * mx
    pred = b0 + b1 * x_te
    return ((y_te - pred) ** 2).mean(axis=0)


def batch_ols2_mse(x1_tr, x2_tr, y_tr, x1_te, x2_te, y_te):
    """Vectorized 2-predictor OLS (1, x1, x2) MSE across trailing shape (..., C, F)."""
    m1 = x1_tr.mean(axis=0)
    m2 = x2_tr.mean(axis=0)
    my = y_tr.mean(axis=0)
    d1 = x1_tr - m1
    d2 = x2_tr - m2
    dy = y_tr - my
    s11 = (d1 * d1).sum(axis=0)
    s22 = (d2 * d2).sum(axis=0)
    s12 = (d1 * d2).sum(axis=0)
    s1y = (d1 * dy).sum(axis=0)
    s2y = (d2 * dy).sum(axis=0)
    det = np.maximum(s11 * s22 - s12 * s12, 1e-30)
    b1 = (s22 * s1y - s12 * s2y) / det
    b2 = (s11 * s2y - s12 * s1y) / det
    b0 = my - b1 * m1 - b2 * m2
    pred = b0 + b1 * x1_te + b2 * x2_te
    return ((y_te - pred) ** 2).mean(axis=0)


def eval_bidir_cell_metrics(td_P, td_M, td_N, td_E, td_Y, do_P, do_M, do_N, do_E, do_Y):
    """Exact bidirectional out-of-cohort cell metrics matching v63."""
    def one_dir(xP, xM, xN, xE, ytr, tP, tM, tN, tE, yte):
        rP = batch_ols1_mse(xP, ytr, tP, yte)
        rM = batch_ols1_mse(xM, ytr, tM, yte)
        rN = batch_ols1_mse(xN, ytr, tN, yte)
        rE = batch_ols1_mse(xE, ytr, tE, yte)
        rMP = batch_ols2_mse(xM, xP, ytr, tM, tP, yte)
        rNP = batch_ols2_mse(xN, xP, ytr, tN, tP, yte)
        rEP = batch_ols2_mse(xE, xP, ytr, tE, tP, yte)
        gM = 100.0 * (rM - rMP) / rM
        gN = 100.0 * (rN - rNP) / rN
        gE = 100.0 * (rE - rEP) / rE
        gP2E = 100.0 * (rP - rE) / rP
        return gM, gN, gE, gM - gE, gP2E

    a = one_dir(td_P, td_M, td_N, td_E, td_Y, do_P, do_M, do_N, do_E, do_Y)
    b = one_dir(do_P, do_M, do_N, do_E, do_Y, td_P, td_M, td_N, td_E, td_Y)
    return tuple(0.5 * (x + y) for x, y in zip(a, b))


def compute_peak_excluded_and_robust_1f(logP):
    """Compute alpha-peak-excluded and asymmetric-IRLS 1/f-adjusted log power.
    logP shape: (N, 24, 26) across FREQS 5..30 Hz.
    """
    lf = np.log10(FREQS)
    X_all = np.column_stack([np.ones_like(lf), lf])  # (26, 2)

    # 1. Alpha-peak-excluded (fit strictly on 5-6 Hz and 15-30 Hz)
    mask_no_alpha = (FREQS <= 6.0) | (FREQS >= 15.0)
    Xm = X_all[mask_no_alpha]
    pinv_m = np.linalg.pinv(Xm)  # (2, 18)
    coef_excl = logP[:, :, mask_no_alpha] @ pinv_m.T  # (N, 24, 2)
    aper_excl = coef_excl @ X_all.T  # (N, 24, 26)
    peak_excl_resid = logP - aper_excl

    # 2. Iterative asymmetric-peak-downweighted (IRLS) log-log fit (specparam-like aperiodic)
    # Iteratively fit weighted linear regression where positive residuals (oscillatory peaks)
    # above 0.5 SD are strongly downweighted (Tukey/asymmetric weights), converging to lower envelope.
    N, C, F = logP.shape
    Y = logP.reshape(N * C, F)
    w = np.ones_like(Y)
    for _ in range(8):
        # Weighted linear regression per row: y ~ b0 + b1 * lf
        sw = w.sum(axis=1)
        sx = (w * lf).sum(axis=1)
        sy = (w * Y).sum(axis=1)
        sxx = (w * lf * lf).sum(axis=1)
        sxy = (w * lf * Y).sum(axis=1)
        det = np.maximum(sw * sxx - sx * sx, 1e-30)
        b1 = (sw * sxy - sx * sy) / det
        b0 = (sy - b1 * sx) / sw
        fit = b0[:, None] + b1[:, None] * lf[None, :]
        res = Y - fit
        mad = np.median(np.abs(res - np.median(res, axis=1, keepdims=True)), axis=1, keepdims=True)
        scale = np.maximum(1.4826 * mad, 1e-4)
        z = res / scale
        # Asymmetric weights: downweight positive oscillatory bumps strongly, mild Huber on negatives
        w = np.where(z > 0.5, 1.0 / (1.0 + (2.0 * (z - 0.5)) ** 2), np.where(z < -2.0, 2.0 / np.abs(z), 1.0))
    robust_resid = (Y - fit).reshape(N, C, F)
    return peak_excl_resid, robust_resid


def run_bootstrap_bias_audit(v63):
    print("\n" + "=" * 95)
    print("1. WHOLE-SCALP 624-CELL BOOTSTRAP BIAS & BC-CI AUDIT (seed=42, B=1,000)")
    print("=" * 95)
    td_P, td_M, td_N, td_E, td_Y = v63["td_P"], v63["td_M"], v63["td_N"], v63["td_E"], v63["td_Y"]
    do_P, do_M, do_N, do_E, do_Y = v63["do_P"], v63["do_M"], v63["do_N"], v63["do_E"], v63["do_Y"]
    n_td, n_do = td_P.shape[0], do_P.shape[0]

    gM0, gN0, gE0, dG0, gP2E0 = eval_bidir_cell_metrics(
        td_P, td_M, td_N, td_E, td_Y, do_P, do_M, do_N, do_E, do_Y
    )
    rng = np.random.default_rng(SEED)
    b_gM = np.empty((B_BOOT, 24, 26), dtype=np.float32)
    b_gN = np.empty((B_BOOT, 24, 26), dtype=np.float32)
    b_gE = np.empty((B_BOOT, 24, 26), dtype=np.float32)
    b_dG = np.empty((B_BOOT, 24, 26), dtype=np.float32)
    b_p2e = np.empty((B_BOOT, 24, 26), dtype=np.float32)

    for bi in range(B_BOOT):
        it = rng.integers(0, n_td, size=n_td)
        id_ = rng.integers(0, n_do, size=n_do)
        gm, gn, ge, dg, p2e = eval_bidir_cell_metrics(
            td_P[it], td_M[it], td_N[it], td_E[it], td_Y[it],
            do_P[id_], do_M[id_], do_N[id_], do_E[id_], do_Y[id_],
        )
        b_gM[bi], b_gN[bi], b_gE[bi], b_dG[bi], b_p2e[bi] = gm, gn, ge, dg, p2e

    bands = [
        ("Theta (5-7 Hz)",    (FREQS >= 5) & (FREQS <= 7)),
        ("Alpha (8-12 Hz)",   (FREQS >= 8) & (FREQS <= 12)),
        ("Low Beta (13-20 Hz)",  (FREQS >= 13) & (FREQS <= 20)),
        ("High Beta (21-30 Hz)", (FREQS >= 21) & (FREQS <= 30)),
        ("All (5-30 Hz)",     np.ones_like(FREQS, dtype=bool)),
    ]
    band_rows = []
    for bname, fmask in bands:
        pt_gM = float(gM0[:, fmask].mean())
        pt_gN = float(gN0[:, fmask].mean())
        pt_gE = float(gE0[:, fmask].mean())
        pt_dG = float(dG0[:, fmask].mean())
        pt_p2e = float(gP2E0[:, fmask].mean())

        bv_gM = b_gM[:, :, fmask].mean(axis=(1, 2))
        bv_gN = b_gN[:, :, fmask].mean(axis=(1, 2))
        bv_gE = b_gE[:, :, fmask].mean(axis=(1, 2))
        bv_dG = b_dG[:, :, fmask].mean(axis=(1, 2))
        bv_p2e = b_p2e[:, :, fmask].mean(axis=(1, 2))

        raw_lo, raw_hi = float(np.percentile(bv_gE, 2.5)), float(np.percentile(bv_gE, 97.5))
        bc_lo, bc_hi, z0 = bc_ci(pt_gE, bv_gE)
        dg_raw_lo, dg_raw_hi = float(np.percentile(bv_dG, 2.5)), float(np.percentile(bv_dG, 97.5))
        dg_bc_lo, dg_bc_hi, _ = bc_ci(pt_dG, bv_dG)
        gm_bc_lo, gm_bc_hi, _ = bc_ci(pt_gM, bv_gM)
        p2e_bc_lo, p2e_bc_hi, _ = bc_ci(pt_p2e, bv_p2e)

        bias_gE = float(bv_gE.mean() - pt_gE)
        se_gE = float(bv_gE.std(ddof=1))
        bias_gM = float(bv_gM.mean() - pt_gM)
        bias_dG = float(bv_dG.mean() - pt_dG)

        band_rows.append(dict(
            band=bname, n_cells=int(24 * fmask.sum()),
            G_M=pt_gM, G_M_bias=bias_gM, G_M_bc_lo=gm_bc_lo, G_M_bc_hi=gm_bc_hi,
            G_N=pt_gN,
            G_E=pt_gE, G_E_boot_mean=float(bv_gE.mean()), G_E_bias=bias_gE, G_E_se=se_gE,
            G_E_raw_lo=raw_lo, G_E_raw_hi=raw_hi,
            G_E_bc_lo=bc_lo, G_E_bc_hi=bc_hi, G_E_z0=z0,
            Delta_G=pt_dG, Delta_G_bias=bias_dG,
            Delta_G_raw_lo=dg_raw_lo, Delta_G_raw_hi=dg_raw_hi,
            Delta_G_bc_lo=dg_bc_lo, Delta_G_bc_hi=dg_bc_hi,
            G_P2E=pt_p2e, G_P2E_bc_lo=p2e_bc_lo, G_P2E_bc_hi=p2e_bc_hi,
        ))
        print(f"  {bname:22s}: G_E={pt_gE:+.2f}% | boot_mean={bv_gE.mean():+.2f}% (bias={bias_gE:+.2f} pp, SE={se_gE:.2f}) | "
              f"Raw=[{raw_lo:+.2f}, {raw_hi:+.2f}] | BC=[{bc_lo:+.2f}, {bc_hi:+.2f}] | "
              f"dG={pt_dG:+.2f} Raw=[{dg_raw_lo:+.2f}, {dg_raw_hi:+.2f}] BC=[{dg_bc_lo:+.2f}, {dg_bc_hi:+.2f}]")

    freq_rows = []
    for fi, f0 in enumerate(FREQS):
        pt_gE = float(gE0[:, fi].mean())
        bv_gE = b_gE[:, :, fi].mean(axis=1)
        pt_dG = float(dG0[:, fi].mean())
        bv_dG = b_dG[:, :, fi].mean(axis=1)
        bc_lo, bc_hi, z0 = bc_ci(pt_gE, bv_gE)
        dg_bc_lo, dg_bc_hi, _ = bc_ci(pt_dG, bv_dG)
        freq_rows.append(dict(
            freq_hz=int(f0),
            G_E=pt_gE, G_E_bias=float(bv_gE.mean() - pt_gE),
            G_E_raw_lo=float(np.percentile(bv_gE, 2.5)), G_E_raw_hi=float(np.percentile(bv_gE, 97.5)),
            G_E_bc_lo=bc_lo, G_E_bc_hi=bc_hi,
            Delta_G=pt_dG, Delta_G_bc_lo=dg_bc_lo, Delta_G_bc_hi=dg_bc_hi,
        ))
    print("\n  Selected frequencies G_E Raw vs BC 95% CIs:")
    for r in freq_rows:
        if r["freq_hz"] in [5, 6, 8, 9, 10, 11, 12, 13, 14, 18, 30]:
            print(f"    {r['freq_hz']:2d} Hz: G_E={r['G_E']:+.2f}% (bias={r['G_E_bias']:+.2f}) | "
                  f"Raw=[{r['G_E_raw_lo']:+.2f}, {r['G_E_raw_hi']:+.2f}] | "
                  f"BC=[{r['G_E_bc_lo']:+.2f}, {r['G_E_bc_hi']:+.2f}]")

    return pd.DataFrame(band_rows), pd.DataFrame(freq_rows)


def run_map_and_idiosyncratic_analyses(v63, pow_out):
    print("\n" + "=" * 95)
    print("2. GROUP-MAP RECONSTRUCTION (WITH PEAK-EXCLUDED / ROBUST 1/f & EXACT BC CIs)")
    print("=" * 95)
    td_Y, do_Y = v63["td_Y"], v63["do_Y"]
    n_td, n_do = td_Y.shape[0], do_Y.shape[0]

    td_pk, td_rob = compute_peak_excluded_and_robust_1f(pow_out["td_logP"])
    do_pk, do_rob = compute_peak_excluded_and_robust_1f(pow_out["do_logP"])

    predictors = {
        "LogBandPower": (pow_out["td_logP"], pow_out["do_logP"]),
        "LogLin1f":     (pow_out["td_perP"], pow_out["do_perP"]),
        "PeakExcl1f":   (td_pk,              do_pk),
        "Robust1f":     (td_rob,             do_rob),
        "RelBandPower": (pow_out["td_relP"], pow_out["do_relP"]),
        "A_M":          (v63["td_M"],        v63["do_M"]),
        "A_N":          (v63["td_N"],        v63["do_N"]),
        "A_E":          (v63["td_E"],        v63["do_E"]),
        "Direct_P_A":   (v63["td_P"],        v63["do_P"]),
    }

    def eval_group_maps(X_td, X_do, Y_td, Y_do):
        mX_td, mX_do = X_td.mean(axis=0), X_do.mean(axis=0)
        mY_td, mY_do = Y_td.mean(axis=0), Y_do.mean(axis=0)
        r_all = 0.5 * (corr1d(mX_td.ravel(), mY_do.ravel()) + corr1d(mX_do.ravel(), mY_td.ravel()))
        rho_all = 0.5 * (
            float(spearmanr(mX_td.ravel(), mY_do.ravel()).statistic)
            + float(spearmanr(mX_do.ravel(), mY_td.ravel()).statistic)
        )
        r_freq = np.array([
            0.5 * (corr1d(mX_td[:, fi], mY_do[:, fi]) + corr1d(mX_do[:, fi], mY_td[:, fi]))
            for fi in range(len(FREQS))
        ])
        r_chan = np.array([
            0.5 * (corr1d(mX_td[ci, :], mY_do[ci, :]) + corr1d(mX_do[ci, :], mY_td[ci, :]))
            for ci in range(len(COMMON_CH))
        ])
        def cal_r2(x1, y1, x2, y2):
            x1f, y1f, x2f, y2f = x1.ravel(), y1.ravel(), x2.ravel(), y2.ravel()
            mx, my = x1f.mean(), y1f.mean()
            b1 = np.sum((x1f - mx) * (y1f - my)) / max(np.sum((x1f - mx) ** 2), 1e-30)
            b0 = my - b1 * mx
            pred = b0 + b1 * x2f
            return 1.0 - np.mean((y2f - pred) ** 2) / np.mean((y2f - y2f.mean()) ** 2)
        r2_cal = 0.5 * (cal_r2(mX_td, mY_td, mX_do, mY_do) + cal_r2(mX_do, mY_do, mX_td, mY_td))
        return r_all, rho_all, r_freq, r_chan, r2_cal

    rng = np.random.default_rng(SEED)
    boot_it = rng.integers(0, n_td, size=(B_BOOT, n_td))
    boot_id = rng.integers(0, n_do, size=(B_BOOT, n_do))

    group_rows = []
    freq_rows = []
    idio_rows = []
    idio_subj_vecs = {}  # store per-subject arrays for paired comparisons

    # Precompute row-wise vectorized correlations for idiosyncratic maps & fingerprinting
    def row_corrs(A_mat, B_mat):
        """A_mat, B_mat: (N, D) -> per-row Pearson r of length N."""
        a = A_mat - A_mat.mean(axis=1, keepdims=True)
        b = B_mat - B_mat.mean(axis=1, keepdims=True)
        num = (a * b).sum(axis=1)
        den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
        return num / np.maximum(den, 1e-30)

    def fingerprint_stats(A_mat, B_mat):
        """Full N x N correlation matrix between A_mat (predictors) and B_mat (targets).
        Returns: diag_r (N,), top1_acc, top5pct_acc, offdiag_mean_r, self_minus_other_mean.
        """
        a = A_mat - A_mat.mean(axis=1, keepdims=True)
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
        b = B_mat - B_mat.mean(axis=1, keepdims=True)
        b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-30)
        C = a @ b.T  # (N, N): row i = subject i's predictor vs all targets j
        N = C.shape[0]
        diag = np.diag(C)
        # Top-1 identification accuracy (both directions: A->B and B->A averaged)
        top1_ab = (np.argmax(C, axis=1) == np.arange(N)).mean()
        top1_ba = (np.argmax(C, axis=0) == np.arange(N)).mean()
        top1 = 0.5 * (top1_ab + top1_ba)
        # Mean off-diagonal correlation per row
        off_mean = (C.sum(axis=1) - diag) / (N - 1)
        # Percentile rank of true match
        ranks = (C >= diag[:, None]).sum(axis=1)  # 1 = best
        top5pct = (ranks <= max(1, int(np.ceil(0.05 * N)))).mean()
        return diag, float(top1), float(top5pct), off_mean

    for pname, (X_td, X_do) in predictors.items():
        r_all, rho_all, r_freq, r_chan, r2_cal = eval_group_maps(X_td, X_do, td_Y, do_Y)
        b_rall = np.empty(B_BOOT)
        b_sp_all = np.empty(B_BOOT)
        b_sp_8_30 = np.empty(B_BOOT)
        b_sp_alp = np.empty(B_BOOT)
        b_sp_bet = np.empty(B_BOOT)
        for bi in range(B_BOOT):
            it, id_ = boot_it[bi], boot_id[bi]
            ra, _, rf, _, _ = eval_group_maps(X_td[it], X_do[id_], td_Y[it], do_Y[id_])
            b_rall[bi] = ra
            b_sp_all[bi] = np.mean(rf)
            b_sp_8_30[bi] = np.mean(rf[3:])
            b_sp_alp[bi] = np.mean(rf[3:8])
            b_sp_bet[bi] = np.mean(rf[8:])

        rall_bc_lo, rall_bc_hi, _ = bc_ci(r_all, b_rall)
        sp_all_pt = float(np.mean(r_freq))
        sp_bc_lo, sp_bc_hi, _ = bc_ci(sp_all_pt, b_sp_all)
        sp_alp_pt = float(np.mean(r_freq[3:8]))
        sp_bet_pt = float(np.mean(r_freq[8:]))
        sp_8_30_pt = float(np.mean(r_freq[3:]))
        sp_8_30_bc_lo, sp_8_30_bc_hi, _ = bc_ci(sp_8_30_pt, b_sp_8_30)
        sp_bet_bc_lo, sp_bet_bc_hi, _ = bc_ci(sp_bet_pt, b_sp_bet)

        # Raw per-subject 624-cell correlation (Split A -> Split B)
        raw_td = row_corrs(X_td.reshape(n_td, -1), td_Y.reshape(n_td, -1))
        raw_do = row_corrs(X_do.reshape(n_do, -1), do_Y.reshape(n_do, -1))
        raw_all = np.concatenate([raw_td, raw_do])

        # Idiosyncratic 1: Training-cohort mean subtracted (zero test-cohort leakage!)
        mu_X_td, mu_X_do = X_td.mean(axis=0), X_do.mean(axis=0)
        mu_Y_td, mu_Y_do = td_Y.mean(axis=0), do_Y.mean(axis=0)
        # Test on DO using TD training means; test on TD using DO training means
        X_do_tr = (X_do - mu_X_td[None, :, :]).reshape(n_do, -1)
        Y_do_tr = (do_Y - mu_Y_td[None, :, :]).reshape(n_do, -1)
        X_td_tr = (X_td - mu_X_do[None, :, :]).reshape(n_td, -1)
        Y_td_tr = (td_Y - mu_Y_do[None, :, :]).reshape(n_td, -1)

        diag_do_tr, top1_do_tr, top5_do_tr, off_do_tr = fingerprint_stats(X_do_tr, Y_do_tr)
        diag_td_tr, top1_td_tr, top5_td_tr, off_td_tr = fingerprint_stats(X_td_tr, Y_td_tr)
        idio_tr_all = np.concatenate([diag_td_tr, diag_do_tr])
        off_tr_all = np.concatenate([off_td_tr, off_do_tr])
        top1_tr = 0.5 * (top1_td_tr + top1_do_tr)
        top5_tr = 0.5 * (top5_td_tr + top5_do_tr)

        # Idiosyncratic 2: Within-cohort demeaned (exact population deviation within each cohort)
        X_do_wi = (X_do - mu_X_do[None, :, :]).reshape(n_do, -1)
        Y_do_wi = (do_Y - mu_Y_do[None, :, :]).reshape(n_do, -1)
        X_td_wi = (X_td - mu_X_td[None, :, :]).reshape(n_td, -1)
        Y_td_wi = (td_Y - mu_Y_td[None, :, :]).reshape(n_td, -1)

        diag_do_wi, top1_do_wi, top5_do_wi, off_do_wi = fingerprint_stats(X_do_wi, Y_do_wi)
        diag_td_wi, top1_td_wi, top5_td_wi, off_td_wi = fingerprint_stats(X_td_wi, Y_td_wi)
        idio_wi_all = np.concatenate([diag_td_wi, diag_do_wi])
        off_wi_all = np.concatenate([off_td_wi, off_do_wi])
        top1_wi = 0.5 * (top1_td_wi + top1_do_wi)
        top5_wi = 0.5 * (top5_td_wi + top5_do_wi)

        # Idiosyncratic 3: Out-of-cohort cell-wise z-scored (training mean & SD per cell)
        sd_X_td = np.maximum(X_td.std(axis=0), 1e-12)
        sd_X_do = np.maximum(X_do.std(axis=0), 1e-12)
        sd_Y_td = np.maximum(td_Y.std(axis=0), 1e-12)
        sd_Y_do = np.maximum(do_Y.std(axis=0), 1e-12)
        X_do_z = ((X_do - mu_X_td) / sd_X_td).reshape(n_do, -1)
        Y_do_z = ((do_Y - mu_Y_td) / sd_Y_td).reshape(n_do, -1)
        X_td_z = ((X_td - mu_X_do) / sd_X_do).reshape(n_td, -1)
        Y_td_z = ((td_Y - mu_Y_do) / sd_Y_do).reshape(n_td, -1)
        diag_do_z, top1_do_z, _, off_do_z = fingerprint_stats(X_do_z, Y_do_z)
        diag_td_z, top1_td_z, _, off_td_z = fingerprint_stats(X_td_z, Y_td_z)
        idio_z_all = np.concatenate([diag_td_z, diag_do_z])
        top1_z = 0.5 * (top1_td_z + top1_do_z)

        idio_subj_vecs[pname] = dict(
            raw=raw_all, tr=idio_tr_all, wi=idio_wi_all, z=idio_z_all,
            off_tr=off_tr_all, off_wi=off_wi_all,
            td_tr=diag_td_tr, do_tr=diag_do_tr, td_wi=diag_td_wi, do_wi=diag_do_wi,
        )

        # Bootstrap CIs for median idiosyncratic r (training-demeaned & within-demeaned)
        b_med_tr = np.empty(B_BOOT)
        b_med_wi = np.empty(B_BOOT)
        b_med_raw = np.empty(B_BOOT)
        for bi in range(B_BOOT):
            it, id_ = boot_it[bi], boot_id[bi]
            b_med_tr[bi] = np.median(np.concatenate([diag_td_tr[it], diag_do_tr[id_]]))
            b_med_wi[bi] = np.median(np.concatenate([diag_td_wi[it], diag_do_wi[id_]]))
            b_med_raw[bi] = np.median(np.concatenate([raw_td[it], raw_do[id_]]))

        group_rows.append(dict(
            predictor=pname,
            overall_r=r_all, overall_r_bc_lo=rall_bc_lo, overall_r_bc_hi=rall_bc_hi,
            overall_r_raw_lo=float(np.percentile(b_rall, 2.5)), overall_r_raw_hi=float(np.percentile(b_rall, 97.5)),
            overall_spearman=rho_all, cal_map_R2=r2_cal,
            spatial_r_all=sp_all_pt, spatial_r_bc_lo=sp_bc_lo, spatial_r_bc_hi=sp_bc_hi,
            spatial_r_raw_lo=float(np.percentile(b_sp_all, 2.5)), spatial_r_raw_hi=float(np.percentile(b_sp_all, 97.5)),
            spatial_r_8_30=sp_8_30_pt, spatial_r_8_30_bc_lo=sp_8_30_bc_lo, spatial_r_8_30_bc_hi=sp_8_30_bc_hi,
            spatial_r_alpha=sp_alp_pt,
            spatial_r_beta=sp_bet_pt, spatial_r_beta_bc_lo=sp_bet_bc_lo, spatial_r_beta_bc_hi=sp_bet_bc_hi,
            spectral_r_ch=float(np.mean(r_chan)),
            subj_raw_med=float(np.median(raw_all)),
            subj_raw_med_lo=float(np.percentile(b_med_raw, 2.5)), subj_raw_med_hi=float(np.percentile(b_med_raw, 97.5)),
            idio_tr_med=float(np.median(idio_tr_all)), idio_tr_mean=float(np.mean(idio_tr_all)),
            idio_tr_lo=float(np.percentile(b_med_tr, 2.5)), idio_tr_hi=float(np.percentile(b_med_tr, 97.5)),
            idio_tr_off_mean=float(np.mean(off_tr_all)), idio_tr_delta=float(np.mean(idio_tr_all - off_tr_all)),
            idio_tr_top1_pct=100.0 * top1_tr, idio_tr_top5_pct=100.0 * top5_tr,
            idio_wi_med=float(np.median(idio_wi_all)), idio_wi_mean=float(np.mean(idio_wi_all)),
            idio_wi_lo=float(np.percentile(b_med_wi, 2.5)), idio_wi_hi=float(np.percentile(b_med_wi, 97.5)),
            idio_wi_off_mean=float(np.mean(off_wi_all)), idio_wi_delta=float(np.mean(idio_wi_all - off_wi_all)),
            idio_wi_top1_pct=100.0 * top1_wi, idio_wi_top5_pct=100.0 * top5_wi,
            idio_z_med=float(np.median(idio_z_all)), idio_z_top1_pct=100.0 * top1_z,
        ))
        for fi, f0 in enumerate(FREQS):
            freq_rows.append(dict(predictor=pname, freq_hz=int(f0), spatial_r=float(r_freq[fi])))

        print(f"  {pname:13s}: 624-cell r={r_all:.3f} BC[{rall_bc_lo:.3f},{rall_bc_hi:.3f}] | "
              f"Topo r(5-30)={sp_all_pt:.3f} BC[{sp_bc_lo:.3f},{sp_bc_hi:.3f}] (Alp:{sp_alp_pt:.3f}, Bet:{sp_bet_pt:.3f}) | "
              f"RawMed={np.median(raw_all):.3f}")

    print("\n" + "=" * 95)
    print("3. INDIVIDUAL-SPECIFIC (POPULATION-DEMEANED) 624-CELL MAP RECONSTRUCTION (N=1,176)")
    print("=" * 95)
    for row in group_rows:
        print(f"  {row['predictor']:13s} | Train-Demeaned: med r={row['idio_tr_med']:.3f} [{row['idio_tr_lo']:.3f},{row['idio_tr_hi']:.3f}] "
              f"(null off={row['idio_tr_off_mean']:+.3f}, Δr={row['idio_tr_delta']:+.3f}, Top1={row['idio_tr_top1_pct']:4.1f}%) | "
              f"Within-Demeaned: med r={row['idio_wi_med']:.3f} [{row['idio_wi_lo']:.3f},{row['idio_wi_hi']:.3f}] "
              f"(null={row['idio_wi_off_mean']:+.3f}, Top1={row['idio_wi_top1_pct']:4.1f}%) | Z-med={row['idio_z_med']:.3f}")

    # Paired comparisons on idiosyncratic maps (A_E vs Direct_P_A, A_E vs A_M, A_N vs A_M, A_E vs PeakExcl1f)
    print("\n  Paired idiosyncratic map comparisons (N=1,176, 1,000 paired bootstrap draws):")
    pair_rows = []
    for mode, label in [("tr", "Train-demeaned"), ("wi", "Within-demeaned")]:
        for a_name, b_name in [("A_E", "Direct_P_A"), ("A_E", "A_M"), ("A_N", "A_M"), ("A_E", "PeakExcl1f"), ("A_E", "LogLin1f")]:
            td_a, do_a = idio_subj_vecs[a_name][f"td_{mode}"], idio_subj_vecs[a_name][f"do_{mode}"]
            td_b, do_b = idio_subj_vecs[b_name][f"td_{mode}"], idio_subj_vecs[b_name][f"do_{mode}"]
            all_a = np.concatenate([td_a, do_a])
            all_b = np.concatenate([td_b, do_b])
            d_med = float(np.median(all_a) - np.median(all_b))
            d_mean = float(np.mean(all_a - all_b))
            frac_gt = 100.0 * float(np.mean(all_a > all_b))
            b_dm = np.empty(B_BOOT)
            b_dmed = np.empty(B_BOOT)
            for bi in range(B_BOOT):
                it, id_ = boot_it[bi], boot_id[bi]
                aa = np.concatenate([td_a[it], do_a[id_]])
                bb = np.concatenate([td_b[it], do_b[id_]])
                b_dm[bi] = np.mean(aa - bb)
                b_dmed[bi] = np.median(aa) - np.median(bb)
            print(f"    [{label:15s}] {a_name:4s} - {b_name:10s}: Δmed={d_med:+.4f} [{np.percentile(b_dmed,2.5):+.4f}, {np.percentile(b_dmed,97.5):+.4f}] | "
                  f"Δmean={d_mean:+.4f} [{np.percentile(b_dm,2.5):+.4f}, {np.percentile(b_dm,97.5):+.4f}] | {a_name}>{b_name}: {frac_gt:.1f}%")
            pair_rows.append(dict(
                mode=mode, a=a_name, b=b_name,
                delta_med=d_med, delta_med_lo=float(np.percentile(b_dmed, 2.5)), delta_med_hi=float(np.percentile(b_dmed, 97.5)),
                delta_mean=d_mean, delta_mean_lo=float(np.percentile(b_dm, 2.5)), delta_mean_hi=float(np.percentile(b_dm, 97.5)),
                pct_a_gt_b=frac_gt,
            ))

    # 4. Between-channel spatial SD across 5-30 Hz (to confirm 14 Hz transition dip!)
    print("\n" + "=" * 95)
    print("4. BETWEEN-CHANNEL SPATIAL SD OF GRAND-MEAN P_B ACROSS 5-30 Hz (14 Hz TRANSITION CHECK)")
    print("=" * 95)
    grand_Y = 0.5 * (td_Y.mean(axis=0) + do_Y.mean(axis=0))  # (24, 26)
    sp_sd = grand_Y.std(axis=0)
    for fi, f0 in enumerate(FREQS):
        if int(f0) in [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 25, 30]:
            top_ch = COMMON_CH[int(np.argmax(grand_Y[:, fi]))]
            bot_ch = COMMON_CH[int(np.argmin(grand_Y[:, fi]))]
            r_ae = [r["spatial_r"] for r in freq_rows if r["predictor"] == "A_E" and r["freq_hz"] == int(f0)][0]
            r_pa = [r["spatial_r"] for r in freq_rows if r["predictor"] == "Direct_P_A" and r["freq_hz"] == int(f0)][0]
            print(f"  {int(f0):2d} Hz: spatial SD={sp_sd[fi]:.4f} (max={top_ch}, min={bot_ch}) | r(A_E)={r_ae:.3f}, r(P_A)={r_pa:.3f}")

    return pd.DataFrame(group_rows), pd.DataFrame(freq_rows), pd.DataFrame(pair_rows), idio_subj_vecs


def audit_48s_stress_tests():
    print("\n" + "=" * 95)
    print("5. 48-s OCCIPITAL STRESS-TEST 95% CIs AUDIT (FROM ARCHIVED CSVs)")
    print("=" * 95)
    for fn in sorted(os.listdir(RES_V13)):
        if any(k in fn.upper() for k in ["GENERAL", "STRESS", "MORLET", "IAF", "V32", "V33", "V34", "V35", "V39", "V48"]):
            if fn.endswith(".csv"):
                print(f"  Found CSV: {fn}")
                df = pd.read_csv(os.path.join(RES_V13, fn))
                if len(df) <= 30:
                    print(df.to_string(index=False))
                else:
                    print(f"    shape={df.shape}, cols={list(df.columns)[:10]}")


def main():
    t0 = time.time()
    cz = np.load(os.path.join(RES_V13, "V63_WHOLE_SCALP_RAW_CACHE.npz"))
    v63 = {k: cz[k].astype(np.float64) for k in cz.files}
    pz = np.load(os.path.join(RES_V13, "V68_WHOLE_SCALP_POWER_CACHE.npz"))
    pow_out = {k: pz[k].astype(np.float64) for k in pz.files}

    df_band, df_freq_boot = run_bootstrap_bias_audit(v63)
    df_group, df_freq_map, df_pairs, idio_vecs = run_map_and_idiosyncratic_analyses(v63, pow_out)
    audit_48s_stress_tests()

    # Save all v24 audit CSVs + idiosyncratic per-subject cache for Figure 6
    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_band.to_csv(os.path.join(out_d, "V71_WHOLE_SCALP_BAND_BC_CI.csv"), index=False)
        df_freq_boot.to_csv(os.path.join(out_d, "V71_WHOLE_SCALP_FREQ_BC_CI.csv"), index=False)
        df_group.to_csv(os.path.join(out_d, "V71_MAP_RECONSTRUCTION_V24_SUMMARY.csv"), index=False)
        df_freq_map.to_csv(os.path.join(out_d, "V71_MAP_RECONSTRUCTION_V24_BY_FREQ.csv"), index=False)
        df_pairs.to_csv(os.path.join(out_d, "V71_IDIOSYNCRATIC_PAIRED_COMPARISONS.csv"), index=False)

    # Save per-subject idiosyncratic r distributions for plotting Panel 6F
    npz_payload = {}
    for pname, d in idio_vecs.items():
        npz_payload[f"{pname}_tr"] = d["tr"].astype(np.float32)
        npz_payload[f"{pname}_wi"] = d["wi"].astype(np.float32)
        npz_payload[f"{pname}_off_tr"] = d["off_tr"].astype(np.float32)
    np.savez_compressed(os.path.join(RES_V13, "V71_IDIOSYNCRATIC_SUBJ_R.npz"), **npz_payload)

    print(f"\nALL v71 AUDITS COMPLETED in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
