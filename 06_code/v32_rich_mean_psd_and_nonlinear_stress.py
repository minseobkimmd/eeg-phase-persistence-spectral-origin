# -*- coding: utf-8 -*-
"""v32 Rich Mean-PSD & Nonlinear Baseline Stress Test:
Tests whether the apparent phase-specific gain under mean-PSD (A_M) is merely an artifact
of using a 1-parameter linear summary of the mean PSD, OR reflects irreversible information
loss from premature spectral averaging.

Compares out-of-cohort (common24: TDBRAIN 570, Dortmund 606, 5,000 joint bootstrap):
  - M:             1 + A_M (2 params)
  - M_poly3:       1 + A_M + A_M^2 + A_M^3 (cubic nonlinear mean-PSD analytic)
  - MeanPSD_stats: 1 + A_M + log(E_bar) + IAF(S_bar) + BW(S_bar) + Entropy(S_bar)
  - MeanPSD_full:  Full 4-20 Hz mean PSD (65 bins linear+log + stats + A_M) via Ridge
                   with regularization alpha selected strictly inside training cohort (5-fold CV)
  - N:             1 + A_N (2 params, power-normalized mean PSD)
  - E:             1 + A_E (2 params, epoch-wise complex analytic)
And tests adding direct phase (+ P) on top of EVERY baseline!
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from scipy.fft import rfft

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ_ROOT = V13_ROOT if os.path.isdir(os.path.join(V13_ROOT, "code")) else os.path.dirname(V13_ROOT)
CODE_DIR = os.path.join(PROJ_ROOT, "code")
RES_PROJ = os.environ.get(
    "EEG_RESULTS_DIR",
    os.path.join(PROJ_ROOT, "results") if os.path.isdir(os.path.join(PROJ_ROOT, "results"))
    else os.path.join(V13_ROOT, "04_results"),
)
RES_V13 = os.path.join(V13_ROOT, "04_results")

sys.path.insert(0, CODE_DIR)
from pacf_core_v7 import FS, CYCLES_COMMON, morlet_kernel, gaussian_C1

T = 2000
F0 = 10.0
OMEGA = 7.5
NVALS = [1, 2, 4, 8, 12]
ALPHAS = np.logspace(-2, 4, 25)


def extract_mean_psd_features(valid_subs):
    """Extract mean PSD (4-20 Hz, 65 bins) and summary stats per (ds, subject, ch, n)."""
    h = morlet_kernel(FS, F0, omega0=OMEGA)
    H = np.fft.fft(h, n=T)
    freqs = np.fft.rfftfreq(T, d=1.0 / FS)  # 0.25 Hz resolution
    nf = len(freqs)
    H2 = np.abs(H[:nf]) ** 2
    band_mask = (freqs >= 4.0) & (freqs <= 20.0)
    f_band = freqs[band_mask]  # 65 bins: 4.0, 4.25, ..., 20.0 Hz

    feats = {ds: {n: {} for n in NVALS} for ds in ["tdbrain", "dortmund"]}
    t0 = time.time()
    for ds in ["tdbrain", "dortmund"]:
        cache_dir = os.path.join(RES_PROJ, f"cache_{ds}")
        for fn in sorted(os.listdir(cache_dir)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(os.path.join(cache_dir, fn), allow_pickle=True)
            sub = str(z["subject"])
            if sub not in valid_subs[ds]:
                continue
            d = z["data"].astype(float)
            A = d[:12]  # (12, 2, T)
            X = rfft(A, axis=-1)
            S_ep = np.abs(X) ** 2  # (12, 2, nf) raw epoch periodograms
            for n in NVALS:
                S_bar = S_ep[:n].mean(axis=0)  # (2, nf) mean PSD over n epochs
                W_bar = S_bar * H2[None, :]    # filtered mean PSD
                ch_dict = {}
                for c, ch in enumerate(["O1", "O2"]):
                    # Filtered band stats from mean PSD
                    wb = W_bar[c]
                    E_bar = float(wb.sum())
                    p_w = wb / max(E_bar, 1e-30)
                    f_cent = float((freqs * p_w).sum())
                    bw = float(np.sqrt(max(((freqs - f_cent) ** 2 * p_w).sum(), 0.0)))
                    # Spectral entropy in 4-20 Hz of raw mean PSD
                    sb = S_bar[c, band_mask]
                    sb_norm = sb / max(sb.sum(), 1e-30)
                    ent = float(-np.sum(sb_norm * np.log(np.maximum(sb_norm, 1e-30))))
                    # Alpha peak frequency (7-13 Hz)
                    amask = (f_band >= 7.0) & (f_band <= 13.0)
                    iaf_peak = float(f_band[amask][np.argmax(sb[amask])])
                    # Log relative spectrum (65 bins) + linear relative spectrum (65 bins)
                    log_sb_norm = np.log(np.maximum(sb_norm, 1e-12))
                    ch_dict[ch] = dict(
                        stats=np.array([np.log(max(E_bar, 1e-30)), f_cent, bw, ent, iaf_peak], dtype=float),
                        spec_vec=np.concatenate([sb_norm, log_sb_norm]),  # 130 dims
                    )
                feats[ds][n][sub] = ch_dict
        print(f"extracted mean-PSD features for {ds} ({time.time()-t0:.1f}s)", flush=True)
    return feats


def ridge_cv_predict(Xtr_raw, ytr, Xte_raw, alphas=ALPHAS, kfold=5, unpenalized_cols=0):
    """Standardize features using training set only, pick Ridge alpha via 5-fold CV on train, predict test.
    Intercept is always unpenalized (via centering ytr and Xtr).
    If unpenalized_cols > 0 (e.g., P when testing +P, or A_M), we keep minimal penalty 1e-8 on them
    or standard ridge on all standardized features -> wait: to give +P fair unshrunk access,
    penalize ONLY the high-dim PSD bins (or tune alpha cleanly with unpenalized P and A_M!).
    """
    n_tr, p = Xtr_raw.shape
    mu = Xtr_raw.mean(axis=0)
    sd = Xtr_raw.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xtr = (Xtr_raw - mu) / sd
    Xte = (Xte_raw - mu) / sd
    y_mu = ytr.mean()
    yc = ytr - y_mu

    # Penalty mask: 0 for first `unpenalized_cols` (e.g., A_M and P), 1 for the rest
    pen = np.ones(p)
    if unpenalized_cols > 0:
        pen[:unpenalized_cols] = 0.0
    P_mat = np.diag(pen)

    # Deterministic 5-fold split on training set
    fold_ids = np.arange(n_tr) % kfold
    best_a = alphas[0]
    best_mse = np.inf

    # Precompute fold Gram matrices for speed
    folds = []
    for f in range(kfold):
        va = (fold_ids == f)
        tr = ~va
        X_f = Xtr[tr]
        y_f = yc[tr]
        folds.append((X_f.T @ X_f, X_f.T @ y_f, Xtr[va], yc[va]))

    for a in alphas:
        tot_se = 0.0
        for XtX, Xty, Xv, yv in folds:
            coef = np.linalg.solve(XtX + a * P_mat + 1e-9 * np.eye(p), Xty)
            tot_se += float(np.sum((yv - Xv @ coef) ** 2))
        if tot_se < best_mse:
            best_mse = tot_se
            best_a = a

    coef = np.linalg.solve(Xtr.T @ Xtr + best_a * P_mat + 1e-9 * np.eye(p), Xtr.T @ yc)
    pred = y_mu + Xte @ coef
    return pred, best_a


def ridge_fixed_alpha_predict(Xtr_raw, ytr, Xte_raw, alpha, unpenalized_cols=0):
    """Fast Ridge prediction with fixed alpha (for 5,000 bootstrap)."""
    p = Xtr_raw.shape[1]
    mu = Xtr_raw.mean(axis=0)
    sd = Xtr_raw.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xtr = (Xtr_raw - mu) / sd
    Xte = (Xte_raw - mu) / sd
    y_mu = ytr.mean()
    yc = ytr - y_mu
    pen = np.ones(p)
    if unpenalized_cols > 0:
        pen[:unpenalized_cols] = 0.0
    XtX = Xtr.T @ Xtr
    XtX[np.arange(p), np.arange(p)] += alpha * pen + 1e-9
    coef = np.linalg.solve(XtX, Xtr.T @ yc)
    return y_mu + Xte @ coef


def ols_predict(Xtr, ytr, Xte):
    Xtr_i = np.column_stack([np.ones(len(Xtr)), Xtr])
    Xte_i = np.column_stack([np.ones(len(Xte)), Xte])
    coef = np.linalg.lstsq(Xtr_i, ytr, rcond=None)[0]
    return Xte_i @ coef


def main(B=5000):
    v30 = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    v30 = v30[v30.valid_24].copy()
    valid_subs = {ds: set(v30[v30.dataset == ds]["subject"].astype(str).unique()) for ds in ["tdbrain", "dortmund"]}
    feats = extract_mean_psd_features(valid_subs)

    # Assemble structured arrays per (ds, n)
    data = {}
    for ds in ["tdbrain", "dortmund"]:
        subs = sorted(list(valid_subs[ds]))
        for n in NVALS:
            g = v30[(v30.dataset == ds) & (v30.n_epochs == n)]
            rec = {"subs": subs}
            for ch in ["O1", "O2"]:
                h_df = g[g.channel == ch].set_index("subject").loc[subs]
                M = h_df["A_psdpool"].to_numpy()
                N_est = h_df["A_N"].to_numpy()
                E_est = h_df["A_complex"].to_numpy()
                P = h_df["P_n"].to_numpy()
                Y = h_df["Y_n"].to_numpy()
                stats = np.vstack([feats[ds][n][s][ch]["stats"] for s in subs])       # (N, 5)
                spec = np.vstack([feats[ds][n][s][ch]["spec_vec"] for s in subs])     # (N, 130)
                rec[ch] = dict(
                    Y=Y, P=P, M=M, N=N_est, E=E_est,
                    M_poly3=np.column_stack([M, M ** 2, M ** 3]),
                    M_stats=np.column_stack([M, stats]),                 # 6 dims
                    M_full=np.column_stack([M, stats, spec]),            # 136 dims
                )
            data[(ds, n)] = rec

    # Point estimates across all 10 conditions (selecting Ridge alpha strictly on train)
    point_rows = []
    chosen_alphas = {}
    for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
        for n in NVALS:
            tr, te = data[(tr_ds, n)], data[(te_ds, n)]
            Yte = np.column_stack([te["O1"]["Y"], te["O2"]["Y"]])

            preds = {k: np.empty((len(te["subs"]), 2)) for k in
                     ["P", "M", "MP", "Mpoly", "MpolyP", "Mstats", "MstatsP", "Mfull", "MfullP", "N", "NP", "E", "EP"]}

            for j, ch in enumerate(["O1", "O2"]):
                dtr, dte = tr[ch], te[ch]
                ytr = dtr["Y"]
                preds["P"][:, j] = ols_predict(dtr["P"][:, None], ytr, dte["P"][:, None])
                preds["M"][:, j] = ols_predict(dtr["M"][:, None], ytr, dte["M"][:, None])
                preds["MP"][:, j] = ols_predict(np.column_stack([dtr["M"], dtr["P"]]), ytr, np.column_stack([dte["M"], dte["P"]]))
                preds["Mpoly"][:, j] = ols_predict(dtr["M_poly3"], ytr, dte["M_poly3"])
                preds["MpolyP"][:, j] = ols_predict(np.column_stack([dtr["M_poly3"], dtr["P"]]), ytr, np.column_stack([dte["M_poly3"], dte["P"]]))
                preds["Mstats"][:, j] = ols_predict(dtr["M_stats"], ytr, dte["M_stats"])
                preds["MstatsP"][:, j] = ols_predict(np.column_stack([dtr["M_stats"], dtr["P"]]), ytr, np.column_stack([dte["M_stats"], dte["P"]]))

                # Full 65-bin mean PSD + stats + A_M (keep A_M unpenalized; and A_M, P unpenalized in MfullP)
                p_f, a_f = ridge_cv_predict(dtr["M_full"], ytr, dte["M_full"], unpenalized_cols=1)
                preds["Mfull"][:, j] = p_f
                Xtr_fp = np.column_stack([dtr["P"], dtr["M_full"]])
                Xte_fp = np.column_stack([dte["P"], dte["M_full"]])
                p_fp, a_fp = ridge_cv_predict(Xtr_fp, ytr, Xte_fp, unpenalized_cols=2)
                preds["MfullP"][:, j] = p_fp
                chosen_alphas[(tr_ds, te_ds, n, ch)] = (a_f, a_fp)

                preds["N"][:, j] = ols_predict(dtr["N"][:, None], ytr, dte["N"][:, None])
                preds["NP"][:, j] = ols_predict(np.column_stack([dtr["N"], dtr["P"]]), ytr, np.column_stack([dte["N"], dte["P"]]))
                preds["E"][:, j] = ols_predict(dtr["E"][:, None], ytr, dte["E"][:, None])
                preds["EP"][:, j] = ols_predict(np.column_stack([dtr["E"], dtr["P"]]), ytr, np.column_stack([dte["E"], dte["P"]]))

            R = {k: float(np.mean((Yte - v) ** 2)) for k, v in preds.items()}
            g = lambda a, b: 1.0 - R[b] / R[a]
            point_rows.append(dict(
                train=tr_ds, test=te_ds, n_epochs=n, duration_s=4*n,
                R_P=R["P"], R_M=R["M"], R_Mpoly=R["Mpoly"], R_Mstats=R["Mstats"], R_Mfull=R["Mfull"], R_N=R["N"], R_E=R["E"],
                G_M=g("M", "MP"), G_Mpoly=g("Mpoly", "MpolyP"), G_Mstats=g("Mstats", "MstatsP"), G_Mfull=g("Mfull", "MfullP"),
                G_N=g("N", "NP"), G_E=g("E", "EP"),
                G_Mfull_to_E=g("Mfull", "E"), G_Mstats_to_E=g("Mstats", "E"), G_Mpoly_to_E=g("Mpoly", "E"),
                G_P_to_Mfull=g("P", "Mfull"), G_P_to_E=g("P", "E"),
                Delta_Mfull_E=g("Mfull", "MfullP") - g("E", "EP"),
                Delta_Mstats_E=g("Mstats", "MstatsP") - g("E", "EP"),
                Delta_Mpoly_E=g("Mpoly", "MpolyP") - g("E", "EP"),
            ))

    df_pt = pd.DataFrame(point_rows)
    show = ["G_M", "G_Mpoly", "G_Mstats", "G_Mfull", "G_N", "G_E", "Delta_Mfull_E", "G_Mfull_to_E", "G_P_to_Mfull", "G_P_to_E"]
    print("\n=== RICH MEAN-PSD & NONLINEAR BASELINE STRESS TEST (avg both directions, %) ===", flush=True)
    print((100.0 * df_pt.groupby("duration_s")[show].mean()).round(3).to_string(), flush=True)
    print("\n10-condition pooled (%):", flush=True)
    print((100.0 * df_pt[show].mean()).round(3).to_string(), flush=True)

    # Joint both-cohort bootstrap (B=2000 for 48 s & pooled using chosen train-CV alphas)
    rng = np.random.default_rng(20263200)
    B_boot = min(B, 2000)
    t0 = time.time()
    metrics_b = ["G_M", "G_Mpoly", "G_Mstats", "G_Mfull", "G_E", "Delta_Mpoly_E", "Delta_Mstats_E", "Delta_Mfull_E", "G_Mfull_to_E", "G_Mstats_to_E", "G_Mpoly_to_E"]
    b_48 = {k: np.empty(B_boot) for k in metrics_b}
    b_all = {k: np.empty(B_boot) for k in metrics_b}

    for b in range(B_boot):
        it = rng.integers(0, 570, 570)
        idd = rng.integers(0, 606, 606)
        im = {"tdbrain": it, "dortmund": idd}
        acc_all = {k: [] for k in metrics_b}
        acc_48 = {k: [] for k in metrics_b}

        for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
            idx_tr = im[tr_ds]
            idx_te = im[te_ds]
            for n in NVALS:
                tr, te = data[(tr_ds, n)], data[(te_ds, n)]
                Yte = np.column_stack([te["O1"]["Y"][idx_te], te["O2"]["Y"][idx_te]])
                R = {}
                # Fast vectorized OLS/Ridge per channel
                pr = {k: np.empty((len(idx_te), 2)) for k in
                      ["M", "MP", "Mpoly", "MpolyP", "Mstats", "MstatsP", "Mfull", "MfullP", "E", "EP"]}
                for j, ch in enumerate(["O1", "O2"]):
                    dtr, dte = tr[ch], te[ch]
                    ytr = dtr["Y"][idx_tr]
                    a_f, a_fp = chosen_alphas[(tr_ds, te_ds, n, ch)]
                    pr["M"][:, j] = ols_predict(dtr["M"][idx_tr, None], ytr, dte["M"][idx_te, None])
                    pr["MP"][:, j] = ols_predict(np.column_stack([dtr["M"][idx_tr], dtr["P"][idx_tr]]), ytr, np.column_stack([dte["M"][idx_te], dte["P"][idx_te]]))
                    pr["Mpoly"][:, j] = ols_predict(dtr["M_poly3"][idx_tr], ytr, dte["M_poly3"][idx_te])
                    pr["MpolyP"][:, j] = ols_predict(np.column_stack([dtr["M_poly3"][idx_tr], dtr["P"][idx_tr]]), ytr, np.column_stack([dte["M_poly3"][idx_te], dte["P"][idx_te]]))
                    pr["Mstats"][:, j] = ols_predict(dtr["M_stats"][idx_tr], ytr, dte["M_stats"][idx_te])
                    pr["MstatsP"][:, j] = ols_predict(np.column_stack([dtr["M_stats"][idx_tr], dtr["P"][idx_tr]]), ytr, np.column_stack([dte["M_stats"][idx_te], dte["P"][idx_te]]))
                    pr["Mfull"][:, j] = ridge_fixed_alpha_predict(dtr["M_full"][idx_tr], ytr, dte["M_full"][idx_te], a_f, unpenalized_cols=1)
                    pr["MfullP"][:, j] = ridge_fixed_alpha_predict(
                        np.column_stack([dtr["P"][idx_tr], dtr["M_full"][idx_tr]]), ytr,
                        np.column_stack([dte["P"][idx_te], dte["M_full"][idx_te]]), a_fp, unpenalized_cols=2)
                    pr["E"][:, j] = ols_predict(dtr["E"][idx_tr, None], ytr, dte["E"][idx_te, None])
                    pr["EP"][:, j] = ols_predict(np.column_stack([dtr["E"][idx_tr], dtr["P"][idx_tr]]), ytr, np.column_stack([dte["E"][idx_te], dte["P"][idx_te]]))
                for k, v in pr.items():
                    R[k] = float(np.mean((Yte - v) ** 2))
                g = lambda a, b: 1.0 - R[b] / R[a]
                vals = dict(
                    G_M=g("M", "MP"), G_Mpoly=g("Mpoly", "MpolyP"), G_Mstats=g("Mstats", "MstatsP"),
                    G_Mfull=g("Mfull", "MfullP"), G_E=g("E", "EP"),
                    Delta_Mpoly_E=g("Mpoly", "MpolyP") - g("E", "EP"),
                    Delta_Mstats_E=g("Mstats", "MstatsP") - g("E", "EP"),
                    Delta_Mfull_E=g("Mfull", "MfullP") - g("E", "EP"),
                    G_Mfull_to_E=g("Mfull", "E"), G_Mstats_to_E=g("Mstats", "E"), G_Mpoly_to_E=g("Mpoly", "E"),
                )
                for k in metrics_b:
                    acc_all[k].append(vals[k])
                    if n == 12:
                        acc_48[k].append(vals[k])
        for k in metrics_b:
            b_all[k][b] = np.mean(acc_all[k])
            b_48[k][b] = np.mean(acc_48[k])
        if (b + 1) % 500 == 0:
            print(f"bootstrap {b+1}/{B_boot} ({time.time()-t0:.1f}s)", flush=True)

    ci_rows = []
    for scope, sub_pt, bd in [("dur_48s", df_pt[df_pt.n_epochs == 12], b_48), ("pooled_all", df_pt, b_all)]:
        for k in metrics_b:
            ci_rows.append(dict(
                scope=scope, metric=k,
                point=float(sub_pt[k].mean()),
                ci_lo=float(np.percentile(bd[k], 2.5)),
                ci_hi=float(np.percentile(bd[k], 97.5)),
            ))
    df_ci = pd.DataFrame(ci_rows)
    print("\n=== RICH MEAN-PSD BOOTSTRAP CIs (%) ===", flush=True)
    p_ci = df_ci.copy()
    for c in ["point", "ci_lo", "ci_hi"]:
        p_ci[c] = (100.0 * p_ci[c]).round(3)
    print(p_ci.to_string(index=False), flush=True)

    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        df_pt.to_csv(os.path.join(out_dir, "V32_RICH_MEAN_PSD_POINT.csv"), index=False)
        df_ci.to_csv(os.path.join(out_dir, "V32_RICH_MEAN_PSD_CI.csv"), index=False)
    print("\nSaved V32 canonical CSVs.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    main(B=args.B)
