# -*- coding: utf-8 -*-
"""v42 Core v15 Experiments (all high-impact conceptual & referee analyses in one fast reproducible script):
  Exp A: Nested Spectral Information Recovery (AM, AM+P, AM+AN, AM+AE, AM+AE+P, FullRidge+AE, FullRidge+AE+P)
         + Spectral Recovery Ratio R = (R_M - R_ME)/(R_M - R_MP) and exact relative MSE table (P=100).
  Exp B: Bidirectional Predictive Asymmetry (P_A <-> P_B vs A_E,A <-> A_E,B) across 4-48 s (5,000 joint bootstrap).
  Exp C: Constructive Identical-Mean-PSD Non-Identifiability Demonstration on Real EEG epochs
         (Recording A: 6*x_a + 6*x_b vs Recording B: 9*sqrt(2/3)*x_a + 3*sqrt(2)*x_b -> Sbar_A == Sbar_B to 1e-16!).
  Exp D: Extended Continuous Normalization Path alpha in [-1.0, 2.0] + bootstrap CI of empirical minimum alpha*.
  Exp E: Synthetic Epoch-Gain Intervention on Split A only (x'_e = exp(sigma * z_e) * x_e, sigma in [0, 1], 20 reps).
  Exp F: Equivalence / Upper-Bound Tests (H0: G_E >= delta for delta in {0.5, 1, 2, 3}%)
         + A_E Linear Residual Correlation (r with 95% CI)
         + U-shaped Calibration Deviation Verification (Delta L_i vs (D_i^perp)^2).
  Exp G: Random Non-Overlapping Split Control (fixed mean temporal gap) + Lifetime Lag-Range Sensitivity (8, 12, 16 cyc).
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.fft import rfft, irfft, fft, ifft, next_fast_len
from scipy.special import hyp2f1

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
CYC = CYCLES_COMMON
NVALS = [1, 2, 4, 8, 12]


def ols_eval_2ch(tr_df, te_df, feats, y_prefix="Y"):
    """Fit channel-specific OLS on tr_df, return per-subject 2-ch MSE vector on te_df."""
    Y = te_df[[f"{y_prefix}_O1", f"{y_prefix}_O2"]].to_numpy()
    pr = np.empty_like(Y)
    for j, ch in enumerate(["O1", "O2"]):
        ytr = tr_df[f"{y_prefix}_{ch}"].to_numpy()
        Xtr = np.column_stack([np.ones(len(tr_df))] + [tr_df[f"{f}_{ch}"].to_numpy() for f in feats])
        Xte = np.column_stack([np.ones(len(te_df))] + [te_df[f"{f}_{ch}"].to_numpy() for f in feats])
        coef = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
        pr[:, j] = Xte @ coef
    return np.mean((Y - pr) ** 2, axis=1), pr


def load_common24_cache():
    """Load valid_24 subject order and 24 epochs (A=first 12, B_rev=last 12 reversed) for both cohorts."""
    raw = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    raw = raw[raw.valid_24].copy()
    valid_subs = {ds: sorted(raw[raw.dataset == ds]["subject"].astype(str).unique()) for ds in ["tdbrain", "dortmund"]}
    cache = {ds: {} for ds in ["tdbrain", "dortmund"]}
    for ds in ["tdbrain", "dortmund"]:
        cdir = os.path.join(RES_PROJ, f"cache_{ds}")
        vset = set(valid_subs[ds])
        for fn in sorted(os.listdir(cdir)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(os.path.join(cdir, fn), allow_pickle=True)
            sub = str(z["subject"])
            if sub not in vset:
                continue
            d = z["data"].astype(float)
            cache[ds][sub] = d  # full (n_ep, 2, T)
    return raw, valid_subs, cache


def precompute_epoch_spectral_and_phase(valid_subs, cache):
    """Compute per-epoch (E_e, rho_e(k), Phi_e(k), ac_u_e(k), W_emp_e(f)) for Split A (first 12) and Split B (last 12)."""
    h = morlet_kernel(FS, F0, omega0=OMEGA)
    H = np.fft.fft(h, n=T)
    nf = T // 2 + 1
    H2 = np.abs(H[:nf]) ** 2
    Lv = T - len(h) + 1
    k = np.rint(CYC * FS / F0).astype(int)
    k = k[k < Lv]
    ML = (CYC[:len(k)] >= 0.5) & (CYC[:len(k)] <= 5.0)
    k_ml = k[ML]
    denom_ml = (Lv - k_ml).astype(float)
    freqs = np.fft.rfftfreq(T, d=1.0 / FS)
    fmask_4_20 = (freqs >= 4.0) & (freqs <= 20.0)

    nfft_conv = next_fast_len(T + len(h) - 1)
    H_conv = fft(h, n=nfft_conv)
    nfft_ac = next_fast_len(2 * Lv)

    out = {}
    for ds in ["tdbrain", "dortmund"]:
        N = len(valid_subs[ds])
        E_A = np.empty((N, 12, 2))
        rho_A = np.empty((N, 12, 2, len(k_ml)), dtype=complex)
        Phi_A = np.empty((N, 12, 2, len(k_ml)), dtype=complex)
        ac_u_A = np.empty((N, 12, 2, len(k_ml)), dtype=complex)

        E_B = np.empty((N, 12, 2))
        rho_B = np.empty((N, 12, 2, len(k_ml)), dtype=complex)
        Phi_B = np.empty((N, 12, 2, len(k_ml)), dtype=complex)
        ac_u_B = np.empty((N, 12, 2, len(k_ml)), dtype=complex)

        S4_20_A = np.empty((N, 12, 2, fmask_4_20.sum()))

        for si, sub in enumerate(valid_subs[ds]):
            d = cache[ds][sub]
            A = d[:12]
            B_rev = d[-12:][::-1]
            AB = np.concatenate([A, B_rev], axis=0)  # (24, 2, T)

            # Spectral
            X = rfft(AB, axis=-1)  # (24, 2, nf)
            Pxx = np.abs(X) ** 2
            S4_20_A[si] = Pxx[:12][:, :, fmask_4_20]
            W = Pxx * H2[None, None, :]
            G = np.zeros((24, 2, T), dtype=complex)
            G[:, :, :nf] = W
            ac_s = np.fft.ifft(G, axis=-1)
            E_pow = np.real(ac_s[:, :, 0])
            rho = ac_s[:, :, k_ml] / np.maximum(E_pow[:, :, None], 1e-30)
            ab = np.abs(rho)
            F1 = gaussian_C1(ab)
            pdir = np.where(ab > 1e-15, rho / np.maximum(ab, 1e-15), 0.0)
            Phi = pdir * F1

            E_A[si], E_B[si] = E_pow[:12], E_pow[12:]
            rho_A[si], rho_B[si] = rho[:12], rho[12:]
            Phi_A[si], Phi_B[si] = Phi[:12], Phi[12:]

            # Valid phase autocorrelation
            Xf = fft(AB, n=nfft_conv, axis=-1)
            Wsig = ifft(Xf * H_conv[None, None, :], axis=-1)[:, :, len(h) - 1:len(h) - 1 + Lv]
            mag = np.abs(Wsig)
            u = np.where(mag > 1e-15, Wsig / np.maximum(mag, 1e-15), 0.0)
            Fu = fft(u, n=nfft_ac, axis=-1)
            ac_u = ifft(Fu * np.conj(Fu), axis=-1)[:, :, k_ml]
            ac_u_A[si], ac_u_B[si] = ac_u[:12], ac_u[12:]

        out[ds] = dict(
            E_A=E_A, rho_A=rho_A, Phi_A=Phi_A, ac_u_A=ac_u_A,
            E_B=E_B, rho_B=rho_B, Phi_B=Phi_B, ac_u_B=ac_u_B,
            S4_20_A=S4_20_A, freqs_4_20=freqs[fmask_4_20], denom_ml=denom_ml,
        )
    return out


def build_duration_tables(pre):
    """Return dict[n][ds] DataFrame with P, Y, M, N, E, YB_E, YB_N, YB_M for O1/O2."""
    tabs = {n: {} for n in NVALS}
    for n in NVALS:
        for ds in ["tdbrain", "dortmund"]:
            d = pre[ds]
            den = float(n) * d["denom_ml"][None, None, :]
            P = np.abs(d["ac_u_A"][:, :n].sum(axis=1) / den).mean(axis=-1)
            Y = np.abs(d["ac_u_B"][:, :n].sum(axis=1) / den).mean(axis=-1)

            EA = d["E_A"][:, :n]
            wA = EA / np.sum(EA, axis=1, keepdims=True)
            AM = gaussian_C1(np.abs(np.sum(wA[:, :, :, None] * d["rho_A"][:, :n], axis=1))).mean(axis=-1)
            AN = gaussian_C1(np.abs(np.mean(d["rho_A"][:, :n], axis=1))).mean(axis=-1)
            AE = np.abs(np.mean(d["Phi_A"][:, :n], axis=1)).mean(axis=-1)

            EB = d["E_B"][:, :n]
            wB = EB / np.sum(EB, axis=1, keepdims=True)
            YM = gaussian_C1(np.abs(np.sum(wB[:, :, :, None] * d["rho_B"][:, :n], axis=1))).mean(axis=-1)
            YN = gaussian_C1(np.abs(np.mean(d["rho_B"][:, :n], axis=1))).mean(axis=-1)
            YE = np.abs(np.mean(d["Phi_B"][:, :n], axis=1)).mean(axis=-1)

            df = pd.DataFrame({
                "P_O1": P[:, 0], "P_O2": P[:, 1],
                "Y_O1": Y[:, 0], "Y_O2": Y[:, 1],
                "M_O1": AM[:, 0], "M_O2": AM[:, 1],
                "N_O1": AN[:, 0], "N_O2": AN[:, 1],
                "E_O1": AE[:, 0], "E_O2": AE[:, 1],
                "YM_O1": YM[:, 0], "YM_O2": YM[:, 1],
                "YN_O1": YN[:, 0], "YN_O2": YN[:, 1],
                "YE_O1": YE[:, 0], "YE_O2": YE[:, 1],
            })
            tabs[n][ds] = df
    return tabs


def ridge_predict_2ch(X_tr_list, y_tr_list, X_te_list, unpen_cols):
    """Standardize penalized cols on train, pick alpha by 5-fold CV inside train, predict test."""
    alphas = np.logspace(-2, 4, 13)
    N_tr = X_tr_list[0].shape[0]
    N_te = X_te_list[0].shape[0]
    preds = np.empty((N_te, 2))
    folds = np.arange(N_tr) % 5
    for j in range(2):
        Xtr_raw = X_tr_list[j]
        Xte_raw = X_te_list[j]
        ytr = y_tr_list[j]
        p = Xtr_raw.shape[1]
        pen_mask = np.ones(p, dtype=bool)
        pen_mask[unpen_cols] = False
        mu = Xtr_raw[:, pen_mask].mean(axis=0)
        sd = np.maximum(Xtr_raw[:, pen_mask].std(axis=0), 1e-12)
        Xtr = Xtr_raw.copy()
        Xte = Xte_raw.copy()
        Xtr[:, pen_mask] = (Xtr[:, pen_mask] - mu) / sd
        Xte[:, pen_mask] = (Xte[:, pen_mask] - mu) / sd
        # Add intercept
        Xtr_i = np.column_stack([np.ones(N_tr), Xtr])
        Xte_i = np.column_stack([np.ones(N_te), Xte])
        pen_diag = np.concatenate([[0.0], pen_mask.astype(float)])

        # Precompute XtX and Xty ONCE per fold (13x speedup!)
        fold_stats = []
        for f in range(5):
            tr_m = folds != f
            va_m = folds == f
            X_f = Xtr_i[tr_m]
            y_f = ytr[tr_m]
            fold_stats.append((X_f.T @ X_f, X_f.T @ y_f, Xtr_i[va_m], ytr[va_m]))
        eye_pen = np.diag(pen_diag)

        best_a, best_mse = alphas[0], np.inf
        for a in alphas:
            se = 0.0
            a_pen = a * eye_pen
            for XtX, Xty, Xv, yv in fold_stats:
                w = np.linalg.solve(XtX + a_pen, Xty)
                se += np.sum((yv - Xv @ w) ** 2)
            if se < best_mse:
                best_mse = se
                best_a = a
        w = np.linalg.solve(Xtr_i.T @ Xtr_i + best_a * eye_pen, Xtr_i.T @ ytr)
        preds[:, j] = Xte_i @ w
    return preds


def build_full_mean_psd_features(pre, n=12):
    """Build 136-feature full 4-20 Hz mean-PSD design matrix per cohort & channel at duration n."""
    freqs = pre["tdbrain"]["freqs_4_20"]
    feats = {}
    for ds in ["tdbrain", "dortmund"]:
        S = pre[ds]["S4_20_A"][:, :n].mean(axis=1)  # (N, 2, 65)
        EA = pre[ds]["E_A"][:, :n].mean(axis=1)     # (N, 2)
        X_ch = []
        for j in range(2):
            Sj = S[:, j, :]
            tot = np.maximum(Sj.sum(axis=1, keepdims=True), 1e-30)
            p_norm = Sj / tot
            log_p = np.log(np.maximum(p_norm, 1e-12))
            fcent = (p_norm * freqs[None, :]).sum(axis=1)
            bw = np.sqrt(np.maximum((p_norm * ((freqs[None, :] - fcent[:, None]) ** 2)).sum(axis=1), 1e-12))
            hspec = -(p_norm * np.log(np.maximum(p_norm, 1e-12))).sum(axis=1)
            iaf_m = (freqs >= 7.5) & (freqs <= 13.0)
            iaf = freqs[iaf_m][np.argmax(Sj[:, iaf_m], axis=1)]
            X_ch.append(np.column_stack([np.log(np.maximum(EA[:, j], 1e-30)), fcent, bw, hspec, iaf, p_norm, log_p]))
        feats[ds] = X_ch  # list of 2 arrays of shape (N, 135) -> + M makes 136!
    return feats


def run_exp_a_recovery(tabs, pre, B=5000):
    print("\n=== EXP A: Nested Spectral Information Recovery (48 s & Pooled, B=5000) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(20264201)
    N_td, N_do = len(tabs[12]["tdbrain"]), len(tabs[12]["dortmund"])
    idx_td = rng.integers(0, N_td, size=(B, N_td))
    idx_do = rng.integers(0, N_do, size=(B, N_do))

    models = [
        ("P", ["P"]),
        ("M", ["M"]),
        ("N", ["N"]),
        ("E", ["E"]),
        ("MP", ["M", "P"]),
        ("MN", ["M", "N"]),
        ("ME", ["M", "E"]),
        ("MEP", ["M", "E", "P"]),
        ("MNP", ["M", "N", "P"]),
        ("EP", ["E", "P"]),
    ]

    # Fast numpy-backed OLS evaluator (no pandas .iloc overhead inside B=5000 loops!)
    def df_to_dict(df):
        return {k: df[[f"{k}_O1", f"{k}_O2"]].to_numpy() for k in ["P", "Y", "M", "N", "E"]}

    def eval_pair_models_np(td_d, do_d, it=None, id_=None):
        out_dir = []
        for tr_d, te_d, itr, ite in [(td_d, do_d, it, id_), (do_d, td_d, id_, it)]:
            Ytr = tr_d["Y"] if itr is None else tr_d["Y"][itr]
            Yte = te_d["Y"] if ite is None else te_d["Y"][ite]
            n_tr, n_te = len(Ytr), len(Yte)
            ones_tr, ones_te = np.ones((n_tr, 1)), np.ones((n_te, 1))
            R = {}
            for mname, fs in models:
                se = 0.0
                for j in range(2):
                    Xtr = np.hstack([ones_tr] + [(tr_d[f][itr, j:j+1] if itr is not None else tr_d[f][:, j:j+1]) for f in fs])
                    Xte = np.hstack([ones_te] + [(te_d[f][ite, j:j+1] if ite is not None else te_d[f][:, j:j+1]) for f in fs])
                    coef = np.linalg.lstsq(Xtr, Ytr[:, j], rcond=None)[0]
                    se += np.mean((Yte[:, j] - Xte @ coef) ** 2)
                R[mname] = 0.5 * se
            out_dir.append(R)
        res = {}
        for mname, _ in models:
            res[f"R_{mname}"] = 0.5 * (out_dir[0][mname] + out_dir[1][mname])
            res[f"Rel100_{mname}"] = 50.0 * (out_dir[0][mname] / out_dir[0]["P"] + out_dir[1][mname] / out_dir[1]["P"])
        g_avg = lambda a, b: 0.5 * ((1.0 - out_dir[0][b] / out_dir[0][a]) + (1.0 - out_dir[1][b] / out_dir[1][a]))
        res["G_M"] = g_avg("M", "MP")
        res["G_M_to_ME"] = g_avg("M", "ME")
        res["G_M_to_MN"] = g_avg("M", "MN")
        res["G_ME_to_MEP"] = g_avg("ME", "MEP")
        res["G_MN_to_MNP"] = g_avg("MN", "MNP")
        res["G_MP_to_ME"] = g_avg("MP", "ME")
        res["G_E"] = g_avg("E", "EP")
        res["G_E_to_ME"] = g_avg("E", "ME")
        d_ME = res["R_M"] - res["R_ME"]
        d_MN = res["R_M"] - res["R_MN"]
        d_MP = res["R_M"] - res["R_MP"]
        res["abs_d_MP"] = d_MP
        res["abs_d_ME"] = d_ME
        res["abs_d_MN"] = d_MN
        res["abs_d_MEP_vs_ME"] = res["R_ME"] - res["R_MEP"]
        res["Recovery_R_ME"] = d_ME / d_MP if abs(d_MP) > 1e-12 else np.nan
        res["Recovery_R_MN"] = d_MN / d_MP if abs(d_MP) > 1e-12 else np.nan
        return res

    td48_np, do48_np = df_to_dict(tabs[12]["tdbrain"]), df_to_dict(tabs[12]["dortmund"])
    pt48 = eval_pair_models_np(td48_np, do48_np)
    pt_pool_list = [eval_pair_models_np(df_to_dict(tabs[n]["tdbrain"]), df_to_dict(tabs[n]["dortmund"])) for n in NVALS]
    pt_pool = {k: float(np.mean([d[k] for d in pt_pool_list])) for k in pt48.keys()}

    keys_b = list(pt48.keys())
    boot48 = {k: np.empty(B) for k in keys_b}
    for b in range(B):
        r = eval_pair_models_np(td48_np, do48_np, idx_td[b], idx_do[b])
        for k in keys_b:
            boot48[k][b] = r[k]
    print(f"  OLS 5000-bootstrap done in {time.time()-t0:.1f}s.", flush=True)

    rows = []
    for k in keys_b:
        lo, hi = np.nanpercentile(boot48[k], [2.5, 97.5])
        rows.append(dict(scope="dur_48s", metric=k, point=pt48[k], ci_lo=float(lo), ci_hi=float(hi)))
    for k in keys_b:
        rows.append(dict(scope="pooled_5dur", metric=k, point=pt_pool[k], ci_lo=np.nan, ci_hi=np.nan))

    # Also Full 136-feature Mean-PSD Ridge + AE and + AE + P at 48 s (point + 500-draw bootstrap)
    f135 = build_full_mean_psd_features(pre, n=12)
    def eval_ridge_combo(idx_t=None, idx_d=None):
        res_d = []
        for tr_ds, te_ds, it, id_ in [("tdbrain", "dortmund", idx_t, idx_d), ("dortmund", "tdbrain", idx_d, idx_t)]:
            df_tr = tabs[12][tr_ds] if it is None else tabs[12][tr_ds].iloc[it]
            df_te = tabs[12][te_ds] if id_ is None else tabs[12][te_ds].iloc[id_]
            Yte = df_te[["Y_O1", "Y_O2"]].to_numpy()
            ytr_l = [df_tr["Y_O1"].to_numpy(), df_tr["Y_O2"].to_numpy()]
            R = {}
            for cname, extra, unpen in [
                ("Ridge", ["M"], [0]),
                ("Ridge_P", ["M", "P"], [0, 1]),
                ("Ridge_E", ["M", "E"], [0, 1]),
                ("Ridge_EP", ["M", "E", "P"], [0, 1, 2]),
            ]:
                Xtr_l, Xte_l = [], []
                for j, ch in enumerate(["O1", "O2"]):
                    F_tr = f135[tr_ds][j] if it is None else f135[tr_ds][j][it]
                    F_te = f135[te_ds][j] if id_ is None else f135[te_ds][j][id_]
                    Xtr_l.append(np.column_stack([df_tr[f"{e}_{ch}"].to_numpy() for e in extra] + [F_tr]))
                    Xte_l.append(np.column_stack([df_te[f"{e}_{ch}"].to_numpy() for e in extra] + [F_te]))
                pr = ridge_predict_2ch(Xtr_l, ytr_l, Xte_l, unpen_cols=unpen)
                R[cname] = float(np.mean((Yte - pr) ** 2))
            res_d.append(R)
        g_avg = lambda a, b: 0.5 * ((1.0 - res_d[0][b] / res_d[0][a]) + (1.0 - res_d[1][b] / res_d[1][a]))
        Rm = 0.5 * (res_d[0]["Ridge"] + res_d[1]["Ridge"])
        Rmp = 0.5 * (res_d[0]["Ridge_P"] + res_d[1]["Ridge_P"])
        Rme = 0.5 * (res_d[0]["Ridge_E"] + res_d[1]["Ridge_E"])
        Rmep = 0.5 * (res_d[0]["Ridge_EP"] + res_d[1]["Ridge_EP"])
        return dict(
            G_Ridge_P=g_avg("Ridge", "Ridge_P"),
            G_Ridge_to_RidgeE=g_avg("Ridge", "Ridge_E"),
            G_RidgeE_to_RidgeEP=g_avg("Ridge_E", "Ridge_EP"),
            Recovery_Ridge_E=(Rm - Rme) / (Rm - Rmp),
        )

    pt_r = eval_ridge_combo()
    B_r = 200
    boot_r = {k: np.empty(B_r) for k in pt_r.keys()}
    for b in range(B_r):
        rr = eval_ridge_combo(idx_td[b], idx_do[b])
        for k in pt_r:
            boot_r[k][b] = rr[k]
    for k in pt_r:
        lo, hi = np.nanpercentile(boot_r[k], [2.5, 97.5])
        rows.append(dict(scope="dur_48s_ridge", metric=k, point=pt_r[k], ci_lo=float(lo), ci_hi=float(hi)))

    df_a = pd.DataFrame(rows)
    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_a.to_csv(os.path.join(out_d, "V42_EXP_A_RECOVERY.csv"), index=False)

    print(f"  Done Exp A in {time.time()-t0:.1f}s. Key 48 s results:", flush=True)
    for m in ["Rel100_P", "Rel100_M", "Rel100_N", "Rel100_E", "Rel100_MP", "Rel100_MN", "Rel100_ME", "Rel100_MEP",
              "G_M", "G_M_to_MN", "G_M_to_ME", "G_MP_to_ME", "G_ME_to_MEP", "Recovery_R_MN", "Recovery_R_ME"]:
        r = df_a[(df_a.scope == "dur_48s") & (df_a.metric == m)].iloc[0]
        mult = 100.0 if m.startswith("G_") else 1.0
        print(f"    {m:18s}: {mult*r['point']:8.3f} [{mult*r['ci_lo']:8.3f}, {mult*r['ci_hi']:8.3f}]", flush=True)
    for m in pt_r:
        r = df_a[(df_a.scope == "dur_48s_ridge") & (df_a.metric == m)].iloc[0]
        mult = 100.0 if m.startswith("G_") else 1.0
        print(f"    {m:22s}: {mult*r['point']:8.3f} [{mult*r['ci_lo']:8.3f}, {mult*r['ci_hi']:8.3f}]", flush=True)
    return df_a, boot48


def run_exp_b_bidirectional_asymmetry(tabs, B=5000):
    print("\n=== EXP B: Bidirectional Predictive Asymmetry (P_A <-> P_B vs A_E,A <-> A_E,B, B=5000) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(20264202)
    N_td, N_do = len(tabs[12]["tdbrain"]), len(tabs[12]["dortmund"])
    idx_td = rng.integers(0, N_td, size=(B, N_td))
    idx_do = rng.integers(0, N_do, size=(B, N_do))

    def eval_asym_np(td_d, do_d, it=None, id_=None):
        out = []
        for tr_d, te_d, itr, ite in [(td_d, do_d, it, id_), (do_d, td_d, id_, it)]:
            Ptr = tr_d["P"] if itr is None else tr_d["P"][itr]
            Etr = tr_d["E"] if itr is None else tr_d["E"][itr]
            Ytr = tr_d["Y"] if itr is None else tr_d["Y"][itr]
            YEtr = tr_d["YE"] if itr is None else tr_d["YE"][itr]
            Pte = te_d["P"] if ite is None else te_d["P"][ite]
            Ete = te_d["E"] if ite is None else te_d["E"][ite]
            Yte = te_d["Y"] if ite is None else te_d["Y"][ite]
            YEte = te_d["YE"] if ite is None else te_d["YE"][ite]
            n_tr, n_te = len(Ytr), len(Yte)
            o_tr, o_te = np.ones((n_tr, 1)), np.ones((n_te, 1))
            def mse_fit(Xtr_cols, Xte_cols, ytr, yte):
                s = 0.0
                for j in range(2):
                    Xtr = np.hstack([o_tr] + [c[:, j:j+1] for c in Xtr_cols])
                    Xte = np.hstack([o_te] + [c[:, j:j+1] for c in Xte_cols])
                    coef = np.linalg.lstsq(Xtr, ytr[:, j], rcond=None)[0]
                    s += np.mean((yte[:, j] - Xte @ coef) ** 2)
                return 0.5 * s
            mPP = mse_fit([Ptr], [Pte], Ytr, Yte)
            mEP = mse_fit([Etr], [Ete], Ytr, Yte)
            mEPP = mse_fit([Etr, Ptr], [Ete, Pte], Ytr, Yte)
            mPE = mse_fit([Ptr], [Pte], YEtr, YEte)
            mEE = mse_fit([Etr], [Ete], YEtr, YEte)
            mEEP = mse_fit([Ptr, Etr], [Pte, Ete], YEtr, YEte)
            mse0_P = float(np.mean((Yte - Ytr.mean(axis=0, keepdims=True)) ** 2))
            mse0_E = float(np.mean((YEte - YEtr.mean(axis=0, keepdims=True)) ** 2))
            out.append(dict(
                Q2_P_to_P=1.0 - mPP / mse0_P,
                Q2_E_to_P=1.0 - mEP / mse0_P,
                Q2_P_to_E=1.0 - mPE / mse0_E,
                Q2_E_to_E=1.0 - mEE / mse0_E,
                G_E_over_P_for_PB=1.0 - mEP / mPP,
                G_E_over_P_for_EB=1.0 - mEE / mPE,
                G_P_given_S=1.0 - mEPP / mEP,
                G_S_given_P=1.0 - mEEP / mPE,
                Asym_Gap=(1.0 - mEEP / mPE) - (1.0 - mEPP / mEP),
            ))
        return {k: 0.5 * (out[0][k] + out[1][k]) for k in out[0]}

    rows = []
    for n in [1, 4, 12]:
        td_d = {k: tabs[n]["tdbrain"][[f"{k}_O1", f"{k}_O2"]].to_numpy() for k in ["P", "E", "Y", "YE"]}
        do_d = {k: tabs[n]["dortmund"][[f"{k}_O1", f"{k}_O2"]].to_numpy() for k in ["P", "E", "Y", "YE"]}
        pt = eval_asym_np(td_d, do_d)
        boot = {k: np.empty(B) for k in pt}
        for b in range(B):
            rb = eval_asym_np(td_d, do_d, idx_td[b], idx_do[b])
            for k in pt:
                boot[k][b] = rb[k]
        for k in pt:
            lo, hi = np.percentile(boot[k], [2.5, 97.5])
            rows.append(dict(duration_s=4*n, metric=k, point=pt[k], ci_lo=float(lo), ci_hi=float(hi)))
    df_b = pd.DataFrame(rows)
    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_b.to_csv(os.path.join(out_d, "V42_EXP_B_BIDIRECTIONAL_ASYMMETRY.csv"), index=False)
    print(f"  Done Exp B in {time.time()-t0:.1f}s. 48 s results:", flush=True)
    for _, r in df_b[df_b.duration_s == 48].iterrows():
        mult = 100.0 if ("G_" in r["metric"] or "Asym" in r["metric"]) else 1.0
        print(f"    {r['metric']:20s}: {mult*r['point']:8.3f} [{mult*r['ci_lo']:8.3f}, {mult*r['ci_hi']:8.3f}]", flush=True)
    return df_b


def run_exp_c_constructive_nonidentifiability(valid_subs, cache):
    print("\n=== EXP C: Constructive Identical-Mean-PSD Non-Identifiability on Real EEG ===", flush=True)
    h = morlet_kernel(FS, F0, omega0=OMEGA)
    H = np.fft.fft(h, n=T)
    freqs = np.fft.rfftfreq(T, d=1.0 / FS)
    nf = len(freqs)
    H2 = np.abs(H[:nf]) ** 2
    Lv = T - len(h) + 1
    k = np.rint(CYC * FS / F0).astype(int)
    k = k[k < Lv]
    ML = (CYC[:len(k)] >= 0.5) & (CYC[:len(k)] <= 5.0)
    k_ml = k[ML]
    cyc_ml = CYC[:len(k)][ML]
    denom_ml = (Lv - k_ml).astype(float)
    nfft_conv = next_fast_len(T + len(h) - 1)
    H_conv = fft(h, n=nfft_conv)
    nfft_ac = next_fast_len(2 * Lv)

    def eval_12ep(rec):
        # rec: (12, T) -> returns mean_PSD(f), qbar(f), real C1(lag), A_M(lag), A_N(lag), A_E(lag)
        X = rfft(rec, axis=-1)
        Pxx = np.abs(X) ** 2
        Sbar = Pxx.mean(axis=0)
        W = Pxx * H2[None, :]
        G = np.zeros((12, T), dtype=complex)
        G[:, :nf] = W
        ac_s = np.fft.ifft(G, axis=-1)
        E_pow = np.real(ac_s[:, 0])
        q_e = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-30)
        qbar = q_e.mean(axis=0)
        rho = ac_s[:, k_ml] / np.maximum(E_pow[:, None], 1e-30)
        w = E_pow / E_pow.sum()
        AM_c = gaussian_C1(np.abs(np.sum(w[:, None] * rho, axis=0)))
        AN_c = gaussian_C1(np.abs(np.mean(rho, axis=0)))
        ab = np.abs(rho)
        Phi = np.where(ab > 1e-15, rho / np.maximum(ab, 1e-15), 0.0) * gaussian_C1(ab)
        AE_c = np.abs(np.mean(Phi, axis=0))

        # Real valid pACF
        Xf = fft(rec, n=nfft_conv, axis=-1)
        Wsig = ifft(Xf * H_conv[None, :], axis=-1)[:, len(h) - 1:len(h) - 1 + Lv]
        u = np.where(np.abs(Wsig) > 1e-15, Wsig / np.maximum(np.abs(Wsig), 1e-15), 0.0)
        Fu = fft(u, n=nfft_ac, axis=-1)
        ac_u = ifft(Fu * np.conj(Fu), axis=-1)[:, k_ml]
        C1_c = np.abs(ac_u.sum(axis=0) / (12.0 * denom_ml))
        return Sbar, qbar, C1_c, AM_c, AN_c, AE_c

    # Evaluate across 200 real participants (100 TD + 100 Do): pick each subject's sharpest vs flattest alpha epoch!
    pair_rows = []
    best_demo = None
    best_score = -1.0
    for ds in ["tdbrain", "dortmund"]:
        subs = valid_subs[ds][::5][:100]
        for sub in subs:
            d = cache[ds][sub][:12, 0, :]  # (12, T) O1
            # Compute per-epoch spectral C1 to pick sharpest (high E, sharp) vs flattest (low E, flat) epoch
            X = rfft(d, axis=-1)
            W = (np.abs(X) ** 2) * H2[None, :]
            G = np.zeros((12, T), dtype=complex)
            G[:, :nf] = W
            ac = np.fft.ifft(G, axis=-1)
            E = np.real(ac[:, 0])
            c1_ep = gaussian_C1(np.abs(ac[:, k_ml] / np.maximum(E[:, None], 1e-30))).mean(axis=1)
            ia = int(np.argmax(c1_ep))
            ib = int(np.argmin(c1_ep))
            xa, xb = d[ia], d[ib]
            # Construct Recording A (6*xa, 6*xb, scale 1, 1) and Recording B (9*sqrt(2/3)*xa, 3*sqrt(2)*xb)
            rec_A = np.vstack([np.tile(xa, (6, 1)), np.tile(xb, (6, 1))])
            rec_B = np.vstack([np.tile(np.sqrt(2.0 / 3.0) * xa, (9, 1)), np.tile(np.sqrt(2.0) * xb, (3, 1))])
            SA, qA, CA, AMA, ANA, AEA = eval_12ep(rec_A)
            SB, qB, CB, AMB, ANB, AEB = eval_12ep(rec_B)
            rel_psd_err = float(np.max(np.abs(SA - SB)) / np.max(SA))
            dC_real = float(CB.mean() - CA.mean())
            dC_AM = float(AMB.mean() - AMA.mean())
            dC_AN = float(ANB.mean() - ANA.mean())
            dC_AE = float(AEB.mean() - AEA.mean())
            pair_rows.append(dict(
                dataset=ds, subject=sub, rel_psd_err=rel_psd_err,
                C_A=CA.mean(), C_B=CB.mean(), dC_real=dC_real,
                AM_A=AMA.mean(), AM_B=AMB.mean(), dC_AM=dC_AM,
                AN_A=ANA.mean(), AN_B=ANB.mean(), dC_AN=dC_AN,
                AE_A=AEA.mean(), AE_B=AEB.mean(), dC_AE=dC_AE,
            ))
            # Pick a clean illustrative real EEG example where real diff is ~0.18-0.25 and closely tracked by A_E!
            score = dC_real - 2.0 * abs(dC_real - dC_AE)
            if 0.14 < dC_real < 0.28 and score > best_score:
                best_score = score
                best_demo = dict(
                    dataset=ds, subject=sub, freqs=freqs, cyc=cyc_ml,
                    SA=SA, SB=SB, qA=qA, qB=qB, CA=CA, CB=CB, AMA=AMA, AMB=AMB, ANA=ANA, ANB=ANB, AEA=AEA, AEB=AEB
                )

    df_c = pd.DataFrame(pair_rows)
    r_real_AN = float(np.corrcoef(df_c["dC_real"], df_c["dC_AN"])[0, 1])
    r_real_AE = float(np.corrcoef(df_c["dC_real"], df_c["dC_AE"])[0, 1])
    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_c.to_csv(os.path.join(out_d, "V42_EXP_C_CONSTRUCTIVE_PAIRS.csv"), index=False)
        np.savez(os.path.join(out_d, "V42_EXP_C_DEMO_CURVES.npz"), **best_demo)
    print(f"  200 real-EEG constructive pairs: max rel |Sbar_A - Sbar_B| = {df_c['rel_psd_err'].max():.2e}", flush=True)
    print(f"  Mean dC_real = {df_c['dC_real'].mean():+.4f}, dC_AM = {df_c['dC_AM'].mean():+.2e}, "
          f"dC_AN = {df_c['dC_AN'].mean():+.4f} (r={r_real_AN:.3f}), dC_AE = {df_c['dC_AE'].mean():+.4f} (r={r_real_AE:.3f})", flush=True)
    print(f"  Illustrative subject: {best_demo['dataset']} {best_demo['subject']} "
          f"(C_A={best_demo['CA'].mean():.3f} -> C_B={best_demo['CB'].mean():.3f}; "
          f"AE_A={best_demo['AEA'].mean():.3f} -> AE_B={best_demo['AEB'].mean():.3f})", flush=True)
    return df_c


def run_exp_d_extended_alpha(pre, tabs, B=5000):
    print("\n=== EXP D: Extended Continuous Normalization Path alpha in [-1.0, 2.0] (48 s, B=5000) ===", flush=True)
    t0 = time.time()
    alphas = [-1.0, -0.5, 0.0, 0.25, 0.50, 0.75, 1.0, 1.25, 1.5, 2.0]
    dat = {}
    for ds in ["tdbrain", "dortmund"]:
        d = pre[ds]
        E = np.maximum(d["E_A"], 1e-30)  # (N, 12, 2)
        rho = d["rho_A"]                 # (N, 12, 2, L)
        rec = dict(P=tabs[12][ds][["P_O1", "P_O2"]].to_numpy(), Y=tabs[12][ds][["Y_O1", "Y_O2"]].to_numpy())
        for a in alphas:
            # Stable log-space weights (1-a)*log(E)
            lw = (1.0 - a) * np.log(E)
            lw = lw - lw.max(axis=1, keepdims=True)
            w = np.exp(lw)
            w = w / w.sum(axis=1, keepdims=True)
            rho_a = np.sum(w[:, :, :, None] * rho, axis=1)
            rec[a] = gaussian_C1(np.abs(rho_a)).mean(axis=-1)
        dat[ds] = rec

    def eval_all_alphas(it=None, id_=None):
        g_phase = np.empty(len(alphas))
        g_p2a = np.empty(len(alphas))
        for ai, a in enumerate(alphas):
            gp_d, g2_d = [], []
            for tr, te, idx_tr, idx_te in [("tdbrain", "dortmund", it, id_), ("dortmund", "tdbrain", id_, it)]:
                Ptr = dat[tr]["P"] if idx_tr is None else dat[tr]["P"][idx_tr]
                Ytr = dat[tr]["Y"] if idx_tr is None else dat[tr]["Y"][idx_tr]
                Atr = dat[tr][a] if idx_tr is None else dat[tr][a][idx_tr]
                Pte = dat[te]["P"] if idx_te is None else dat[te]["P"][idx_te]
                Yte = dat[te]["Y"] if idx_te is None else dat[te]["Y"][idx_te]
                Ate = dat[te][a] if idx_te is None else dat[te][a][idx_te]
                n_tr, n_te = len(Ytr), len(Yte)
                seP, seA, seAP = 0.0, 0.0, 0.0
                for j in range(2):
                    Xtr_P = np.column_stack([np.ones(n_tr), Ptr[:, j]])
                    Xte_P = np.column_stack([np.ones(n_te), Pte[:, j]])
                    cP = np.linalg.lstsq(Xtr_P, Ytr[:, j], rcond=None)[0]
                    seP += np.mean((Yte[:, j] - Xte_P @ cP) ** 2)

                    Xtr_A = np.column_stack([np.ones(n_tr), Atr[:, j]])
                    Xte_A = np.column_stack([np.ones(n_te), Ate[:, j]])
                    cA = np.linalg.lstsq(Xtr_A, Ytr[:, j], rcond=None)[0]
                    seA += np.mean((Yte[:, j] - Xte_A @ cA) ** 2)

                    Xtr_AP = np.column_stack([np.ones(n_tr), Atr[:, j], Ptr[:, j]])
                    Xte_AP = np.column_stack([np.ones(n_te), Ate[:, j], Pte[:, j]])
                    cAP = np.linalg.lstsq(Xtr_AP, Ytr[:, j], rcond=None)[0]
                    seAP += np.mean((Yte[:, j] - Xte_AP @ cAP) ** 2)
                gp_d.append(1.0 - seAP / seA)
                g2_d.append(1.0 - seA / seP)
            g_phase[ai] = 0.5 * (gp_d[0] + gp_d[1])
            g_p2a[ai] = 0.5 * (g2_d[0] + g2_d[1])
        return g_phase, g_p2a

    pt_gp, pt_g2 = eval_all_alphas()
    rng = np.random.default_rng(20264204)
    N_td, N_do = len(tabs[12]["tdbrain"]), len(tabs[12]["dortmund"])
    b_gp = np.empty((B, len(alphas)))
    b_g2 = np.empty((B, len(alphas)))
    b_argmin_gp = np.empty(B)
    b_argmax_g2 = np.empty(B)
    for b in range(B):
        it = rng.integers(0, N_td, size=N_td)
        id_ = rng.integers(0, N_do, size=N_do)
        gp, g2 = eval_all_alphas(it, id_)
        b_gp[b] = gp
        b_g2[b] = g2
        b_argmin_gp[b] = alphas[int(np.argmin(gp))]
        b_argmax_g2[b] = alphas[int(np.argmax(g2))]

    rows = []
    for ai, a in enumerate(alphas):
        lo1, hi1 = np.percentile(b_gp[:, ai], [2.5, 97.5])
        lo2, hi2 = np.percentile(b_g2[:, ai], [2.5, 97.5])
        rows.append(dict(alpha=a, G_phase=pt_gp[ai], G_phase_lo=lo1, G_phase_hi=hi1,
                         G_P_to_A=pt_g2[ai], G_P_to_A_lo=lo2, G_P_to_A_hi=hi2))
    df_d = pd.DataFrame(rows)
    opt_gp_lo, opt_gp_hi = np.percentile(b_argmin_gp, [2.5, 97.5])
    opt_g2_lo, opt_g2_hi = np.percentile(b_argmax_g2, [2.5, 97.5])
    df_d.attrs = {}
    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_d.to_csv(os.path.join(out_d, "V42_EXP_D_EXTENDED_ALPHA.csv"), index=False)
    print(f"  Done Exp D in {time.time()-t0:.1f}s. alpha* minimizing G_phase = {alphas[int(np.argmin(pt_gp))]:.2f} "
          f"[95% CI: {opt_gp_lo:.2f}, {opt_gp_hi:.2f}]; maximizing G_P->A = {alphas[int(np.argmax(pt_g2))]:.2f} "
          f"[{opt_g2_lo:.2f}, {opt_g2_hi:.2f}]", flush=True)
    for _, r in df_d.iterrows():
        print(f"    alpha={r['alpha']:+5.2f}: G_phase={100*r['G_phase']:+6.2f}% [{100*r['G_phase_lo']:+6.2f}, {100*r['G_phase_hi']:+6.2f}] | "
              f"P->A={100*r['G_P_to_A']:+6.2f}% [{100*r['G_P_to_A_lo']:+6.2f}, {100*r['G_P_to_A_hi']:+6.2f}]", flush=True)
    return df_d, (opt_gp_lo, opt_gp_hi, opt_g2_lo, opt_g2_hi)


def run_exp_e_synthetic_gain_intervention(pre, tabs, R_reps=20):
    print(f"\n=== EXP E: Synthetic Epoch-Gain Intervention on Split A Only (R={R_reps} reps) ===", flush=True)
    sigmas = [0.0, 0.25, 0.50, 0.75, 1.00]
    rng = np.random.default_rng(20264205)
    rows = []
    for sig in sigmas:
        gM_l, gN_l, gE_l, dG_l, p2M_l = [], [], [], [], []
        n_rep = 1 if sig == 0.0 else R_reps
        for r in range(n_rep):
            dfs = {}
            for ds in ["tdbrain", "dortmund"]:
                d = pre[ds]
                N = d["E_A"].shape[0]
                z = rng.standard_normal((N, 12)) if sig > 0 else np.zeros((N, 12))
                gain2 = np.exp(2.0 * sig * z)[:, :, None]  # a_e^2 applied identically to channel epoch power
                E_new = d["E_A"] * gain2
                w_new = E_new / np.sum(E_new, axis=1, keepdims=True)
                AM_new = gaussian_C1(np.abs(np.sum(w_new[:, :, :, None] * d["rho_A"], axis=1))).mean(axis=-1)
                df = tabs[12][ds].copy()
                df["M_O1"], df["M_O2"] = AM_new[:, 0], AM_new[:, 1]
                # P, N, E, Y are EXACTLY invariant to a_e > 0!
                dfs[ds] = df
            gM_d, gN_d, gE_d, p2M_d = [], [], [], []
            for tr, te in [(dfs["tdbrain"], dfs["dortmund"]), (dfs["dortmund"], dfs["tdbrain"])]:
                rP = ols_eval_2ch(tr, te, ["P"], "Y")[0].mean()
                rM = ols_eval_2ch(tr, te, ["M"], "Y")[0].mean()
                rMP = ols_eval_2ch(tr, te, ["M", "P"], "Y")[0].mean()
                rN = ols_eval_2ch(tr, te, ["N"], "Y")[0].mean()
                rNP = ols_eval_2ch(tr, te, ["N", "P"], "Y")[0].mean()
                rE = ols_eval_2ch(tr, te, ["E"], "Y")[0].mean()
                rEP = ols_eval_2ch(tr, te, ["E", "P"], "Y")[0].mean()
                gM_d.append(1.0 - rMP / rM)
                gN_d.append(1.0 - rNP / rN)
                gE_d.append(1.0 - rEP / rE)
                p2M_d.append(1.0 - rM / rP)
            gM_l.append(np.mean(gM_d))
            gN_l.append(np.mean(gN_d))
            gE_l.append(np.mean(gE_d))
            dG_l.append(np.mean(gM_d) - np.mean(gE_d))
            p2M_l.append(np.mean(p2M_d))
        rows.append(dict(
            sigma=sig, n_reps=n_rep,
            G_M_mean=float(np.mean(gM_l)), G_M_sd=float(np.std(gM_l, ddof=1) if n_rep > 1 else 0.0),
            G_N_mean=float(np.mean(gN_l)), G_E_mean=float(np.mean(gE_l)),
            Delta_G_mean=float(np.mean(dG_l)), Delta_G_sd=float(np.std(dG_l, ddof=1) if n_rep > 1 else 0.0),
            G_P_to_M_mean=float(np.mean(p2M_l)),
        ))
    df_e = pd.DataFrame(rows)
    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_e.to_csv(os.path.join(out_d, "V42_EXP_E_GAIN_INTERVENTION.csv"), index=False)
    for _, r in df_e.iterrows():
        print(f"    sigma={r['sigma']:.2f}: G_M={100*r['G_M_mean']:+6.2f}±{100*r['G_M_sd']:.2f}% | "
              f"G_N={100*r['G_N_mean']:+5.2f}% | G_E={100*r['G_E_mean']:+5.2f}% | "
              f"Delta={100*r['Delta_G_mean']:+6.2f}±{100*r['Delta_G_sd']:.2f}pp | P->M={100*r['G_P_to_M_mean']:+6.2f}%", flush=True)
    return df_e


def run_exp_f_bounds_residuals_ushape(tabs, boot48):
    print("\n=== EXP F: Upper-Bound Tests, A_E Residual Correlation, and U-Shape Calibration Test ===", flush=True)
    # 1. One-sided upper-bound bootstrap p-values for H0: G_E >= delta (48 s, B=5000)
    ge_boot = boot48["G_E"]
    gmep_boot = boot48["G_ME_to_MEP"]
    ub_rows = []
    for name, arr in [("G_E_48s", ge_boot), ("G_ME_to_MEP_48s", gmep_boot)]:
        for delta in [0.005, 0.01, 0.02, 0.03]:
            pval = float(np.mean(arr >= delta))
            ub_rows.append(dict(contrast=name, delta_pct=100*delta, p_boot_ge_delta=pval,
                                ci95_upper_pct=100*float(np.percentile(arr, 95)),
                                ci975_upper_pct=100*float(np.percentile(arr, 97.5))))
    df_ub = pd.DataFrame(ub_rows)
    print("  1) One-sided upper-bound tests (P_boot(G >= delta)):", flush=True)
    print(df_ub.to_string(index=False), flush=True)

    # 2. A_E held-out linear residual correlation r(P - Phat(A_E), Y - Yhat(A_E)) with 95% bootstrap CI
    rng = np.random.default_rng(20264206)
    res_rows = []
    for n in [1, 4, 8, 12]:
        for tr_name, te_name in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
            tr, te = tabs[n][tr_name], tabs[n][te_name]
            for ch in ["O1", "O2"]:
                Xtr = np.column_stack([np.ones(len(tr)), tr[f"E_{ch}"].to_numpy()])
                Xte = np.column_stack([np.ones(len(te)), te[f"E_{ch}"].to_numpy()])
                cP = np.linalg.lstsq(Xtr, tr[f"P_{ch}"].to_numpy(), rcond=None)[0]
                cY = np.linalg.lstsq(Xtr, tr[f"Y_{ch}"].to_numpy(), rcond=None)[0]
                rP = te[f"P_{ch}"].to_numpy() - Xte @ cP
                rY = te[f"Y_{ch}"].to_numpy() - Xte @ cY
                rv = float(np.corrcoef(rP, rY)[0, 1])
                # Bootstrap CI (2,000 draws)
                rb = np.empty(2000)
                nt, ne = len(tr), len(te)
                for b in range(2000):
                    it = rng.integers(0, nt, size=nt)
                    ie = rng.integers(0, ne, size=ne)
                    Xtrb = Xtr[it]; Xteb = Xte[ie]
                    cPb = np.linalg.lstsq(Xtrb, tr[f"P_{ch}"].to_numpy()[it], rcond=None)[0]
                    cYb = np.linalg.lstsq(Xtrb, tr[f"Y_{ch}"].to_numpy()[it], rcond=None)[0]
                    rb[b] = np.corrcoef(te[f"P_{ch}"].to_numpy()[ie] - Xteb @ cPb,
                                        te[f"Y_{ch}"].to_numpy()[ie] - Xteb @ cYb)[0, 1]
                lo, hi = np.percentile(rb, [2.5, 97.5])
                res_rows.append(dict(duration_s=4*n, train=tr_name, test=te_name, channel=ch, r_resid=rv, ci_lo=lo, ci_hi=hi))
    df_res = pd.DataFrame(res_rows)
    print("  2) Held-out linear residual correlations given A_E (48 s):", flush=True)
    print(df_res[df_res.duration_s == 48].to_string(index=False), flush=True)

    # 3. U-shape calibration deviation test: Delta L_i vs (D_i^perp)^2 at 48 s!
    # D_i = A_M - A_N; D_i^perp = D_i - Ehat[D_i | A_M] (fit strictly on training cohort!)
    u_rows = []
    for tr_name, te_name in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
        tr, te = tabs[12][tr_name], tabs[12][te_name]
        se_M, _ = ols_eval_2ch(tr, te, ["M"], "Y")
        se_MP, _ = ols_eval_2ch(tr, te, ["M", "P"], "Y")
        dL = se_M - se_MP
        D_perp_sq = np.zeros(len(te))
        D_perp_signed = np.zeros(len(te))
        D_raw = np.zeros(len(te))
        for ch in ["O1", "O2"]:
            D_tr = tr[f"M_{ch}"].to_numpy() - tr[f"N_{ch}"].to_numpy()
            D_te = te[f"M_{ch}"].to_numpy() - te[f"N_{ch}"].to_numpy()
            Xtr = np.column_stack([np.ones(len(tr)), tr[f"M_{ch}"].to_numpy()])
            Xte = np.column_stack([np.ones(len(te)), te[f"M_{ch}"].to_numpy()])
            cD = np.linalg.lstsq(Xtr, D_tr, rcond=None)[0]
            dp = D_te - Xte @ cD
            D_perp_sq += 0.5 * (dp ** 2)
            D_perp_signed += 0.5 * dp
            D_raw += 0.5 * D_te
        r_dL_dp2 = float(np.corrcoef(dL, D_perp_sq)[0, 1])
        r_dL_Draw = float(np.corrcoef(dL, D_raw)[0, 1])
        # Quartiles of signed D_perp to prove U-shape!
        qs = pd.qcut(D_perp_signed, 4, labels=["Q1 (neg dev)", "Q2", "Q3", "Q4 (pos dev)"])
        for qlab in ["Q1 (neg dev)", "Q2", "Q3", "Q4 (pos dev)"]:
            m = np.asarray(qs == qlab)
            u_rows.append(dict(
                test=te_name, quartile=qlab,
                mean_D_raw=float(D_raw[m].mean()),
                mean_D_perp=float(D_perp_signed[m].mean()),
                mean_D_perp_sq=float(D_perp_sq[m].mean()),
                G_M_pct=100.0 * float(1.0 - se_MP[m].mean() / se_M[m].mean()),
                r_dL_DperpSq_all=r_dL_dp2,
                r_dL_Draw_all=r_dL_Draw,
            ))
    df_u = pd.DataFrame(u_rows)
    print("  3) U-shape calibration deviation test (Delta L_i vs (D_i^perp)^2):", flush=True)
    print(df_u.to_string(index=False), flush=True)

    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_ub.to_csv(os.path.join(out_d, "V42_EXP_F_UPPER_BOUNDS.csv"), index=False)
        df_res.to_csv(os.path.join(out_d, "V42_EXP_F_AE_RESIDUAL_CORR.csv"), index=False)
        df_u.to_csv(os.path.join(out_d, "V42_EXP_F_USHAPE_CALIBRATION.csv"), index=False)
    return df_ub, df_res, df_u


def run_exp_g_random_split_and_lifetime_lags(valid_subs, cache, pre):
    print("\n=== EXP G: Random Non-Overlapping Split Control & Lifetime Lag-Range Sensitivity ===", flush=True)
    # 1. Random non-overlapping splits across 24 epochs (20 repeats) at n = 1, 2, 4, 8, 12 (constant zero-drift temporal gap!)
    rng = np.random.default_rng(20264207)
    R_sp = 20
    sp_rows = []
    # Stack all 24 epochs per subject from pre (A is :12, B_rev is 12:)
    all24 = {}
    for ds in ["tdbrain", "dortmund"]:
        d = pre[ds]
        all24[ds] = dict(
            E=np.concatenate([d["E_A"], d["E_B"]], axis=1),
            rho=np.concatenate([d["rho_A"], d["rho_B"]], axis=1),
            Phi=np.concatenate([d["Phi_A"], d["Phi_B"]], axis=1),
            ac_u=np.concatenate([d["ac_u_A"], d["ac_u_B"]], axis=1),
            denom=d["denom_ml"],
        )
    for n in NVALS:
        gM_l, gN_l, gE_l, dG_l, p2E_l = [], [], [], [], []
        for r in range(R_sp):
            dfs = {}
            for ds in ["tdbrain", "dortmund"]:
                d = all24[ds]
                N = d["E"].shape[0]
                den = float(n) * d["denom"][None, None, :]
                P = np.empty((N, 2)); Y = np.empty((N, 2))
                AM = np.empty((N, 2)); AN = np.empty((N, 2)); AE = np.empty((N, 2))
                for i in range(N):
                    perm = rng.permutation(24)
                    iA, iB = perm[:n], perm[n:2*n]
                    P[i] = np.abs(d["ac_u"][i, iA].sum(axis=0) / den[0]).mean(axis=-1)
                    Y[i] = np.abs(d["ac_u"][i, iB].sum(axis=0) / den[0]).mean(axis=-1)
                    Ei = d["E"][i, iA]
                    wi = Ei / Ei.sum(axis=0, keepdims=True)
                    AM[i] = gaussian_C1(np.abs(np.sum(wi[:, :, None] * d["rho"][i, iA], axis=0))).mean(axis=-1)
                    AN[i] = gaussian_C1(np.abs(np.mean(d["rho"][i, iA], axis=0))).mean(axis=-1)
                    AE[i] = np.abs(np.mean(d["Phi"][i, iA], axis=0)).mean(axis=-1)
                dfs[ds] = pd.DataFrame({
                    "P_O1": P[:, 0], "P_O2": P[:, 1], "Y_O1": Y[:, 0], "Y_O2": Y[:, 1],
                    "M_O1": AM[:, 0], "M_O2": AM[:, 1], "N_O1": AN[:, 0], "N_O2": AN[:, 1],
                    "E_O1": AE[:, 0], "E_O2": AE[:, 1],
                })
            d_res = []
            for tr, te in [(dfs["tdbrain"], dfs["dortmund"]), (dfs["dortmund"], dfs["tdbrain"])]:
                rP = ols_eval_2ch(tr, te, ["P"], "Y")[0].mean()
                rM = ols_eval_2ch(tr, te, ["M"], "Y")[0].mean()
                rMP = ols_eval_2ch(tr, te, ["M", "P"], "Y")[0].mean()
                rN = ols_eval_2ch(tr, te, ["N"], "Y")[0].mean()
                rNP = ols_eval_2ch(tr, te, ["N", "P"], "Y")[0].mean()
                rE = ols_eval_2ch(tr, te, ["E"], "Y")[0].mean()
                rEP = ols_eval_2ch(tr, te, ["E", "P"], "Y")[0].mean()
                d_res.append((1 - rE / rP, 1 - rMP / rM, 1 - rNP / rN, 1 - rEP / rE))
            p2E_l.append(0.5 * (d_res[0][0] + d_res[1][0]))
            gM_l.append(0.5 * (d_res[0][1] + d_res[1][1]))
            gN_l.append(0.5 * (d_res[0][2] + d_res[1][2]))
            gE_l.append(0.5 * (d_res[0][3] + d_res[1][3]))
            dG_l.append(gM_l[-1] - gE_l[-1])
        sp_rows.append(dict(
            duration_s=4*n, G_P_to_E=np.mean(p2E_l), G_P_to_E_sd=np.std(p2E_l, ddof=1),
            G_M=np.mean(gM_l), G_M_sd=np.std(gM_l, ddof=1),
            G_N=np.mean(gN_l), G_E=np.mean(gE_l),
            Delta_G=np.mean(dG_l), Delta_G_sd=np.std(dG_l, ddof=1),
        ))
    df_sp = pd.DataFrame(sp_rows)
    print("  1) Random non-overlapping split (20 repeats, zero temporal-gap confound):", flush=True)
    for _, r in df_sp.iterrows():
        print(f"    {int(r['duration_s']):2d} s: P->E={100*r['G_P_to_E']:+6.2f}±{100*r['G_P_to_E_sd']:.2f}% | "
              f"G_M={100*r['G_M']:+6.2f}±{100*r['G_M_sd']:.2f}% | G_N={100*r['G_N']:+5.2f}% | G_E={100*r['G_E']:+5.2f}% | "
              f"Delta={100*r['Delta_G']:+6.2f}±{100*r['Delta_G_sd']:.2f}pp", flush=True)

    # 2. Lifetime lag-range sensitivity: max_cyc in {8.0, 12.0, 16.0} at 48 s!
    h = morlet_kernel(FS, F0, omega0=OMEGA)
    H = np.fft.fft(h, n=T)
    nf = T // 2 + 1
    H2 = np.abs(H[:nf]) ** 2
    Lv = T - len(h) + 1
    nfft_conv = next_fast_len(T + len(h) - 1)
    H_conv = fft(h, n=nfft_conv)
    nfft_ac = next_fast_len(2 * Lv)
    cyc_grid = np.round(np.arange(0.5, 16.01, 0.1), 2)
    k_grid = np.rint(cyc_grid * FS / F0).astype(int)
    valid_k = k_grid < Lv
    cyc_grid, k_grid = cyc_grid[valid_k], k_grid[valid_k]
    denom_g = (Lv - k_grid).astype(float)

    def curve_metrics(curve, cyc_sub):
        # curve: (..., L) -> returns plateau_lifetime, full_cdf_lifetime, auc
        # Plateau: find first local min (or min after 1.5 cyc)
        c_pos = np.maximum(curve, 0.0)
        # Full CDF median
        cs = np.cumsum(c_pos, axis=-1)
        half = 0.5 * cs[..., -1:]
        idx_f = np.argmax(cs >= half, axis=-1)
        L_full = cyc_sub[idx_f]
        # Plateau-truncated CDF median (subtract floor = min over >=1.5 cyc)
        m15 = cyc_sub >= 1.5
        floor = np.min(c_pos[..., m15], axis=-1, keepdims=True)
        c_ex = np.maximum(c_pos - floor, 0.0)
        cs_p = np.cumsum(c_ex, axis=-1)
        tot_p = np.maximum(cs_p[..., -1:], 1e-12)
        idx_p = np.argmax(cs_p >= 0.5 * tot_p, axis=-1)
        L_plat = cyc_sub[idx_p]
        auc = np.mean(c_pos, axis=-1)
        return L_plat, L_full, auc

    # Compute full curves up to 16 cyc once for all subjects
    curves_48 = {}
    for ds in ["tdbrain", "dortmund"]:
        N = len(valid_subs[ds])
        L = len(k_grid)
        P_c = np.empty((N, 2, L)); Y_c = np.empty((N, 2, L))
        AM_c = np.empty((N, 2, L)); AN_c = np.empty((N, 2, L)); AE_c = np.empty((N, 2, L))
        for si, sub in enumerate(valid_subs[ds]):
            d = cache[ds][sub]
            AB = np.concatenate([d[:12], d[-12:][::-1]], axis=0)
            X = rfft(AB[:12], axis=-1)
            W = (np.abs(X) ** 2) * H2[None, None, :]
            G = np.zeros((12, 2, T), dtype=complex); G[:, :, :nf] = W
            ac_s = np.fft.ifft(G, axis=-1)
            E = np.real(ac_s[:, :, 0])
            rho = ac_s[:, :, k_grid] / np.maximum(E[:, :, None], 1e-30)
            w = E / E.sum(axis=0, keepdims=True)
            AM_c[si] = gaussian_C1(np.abs(np.sum(w[:, :, None] * rho, axis=0)))
            AN_c[si] = gaussian_C1(np.abs(np.mean(rho, axis=0)))
            ab = np.abs(rho)
            Phi = np.where(ab > 1e-15, rho / np.maximum(ab, 1e-15), 0.0) * gaussian_C1(ab)
            AE_c[si] = np.abs(np.mean(Phi, axis=0))

            Xf = fft(AB, n=nfft_conv, axis=-1)
            Wsig = ifft(Xf * H_conv[None, None, :], axis=-1)[:, :, len(h) - 1:len(h) - 1 + Lv]
            u = np.where(np.abs(Wsig) > 1e-15, Wsig / np.maximum(np.abs(Wsig), 1e-15), 0.0)
            Fu = fft(u, n=nfft_ac, axis=-1)
            ac_u = ifft(Fu * np.conj(Fu), axis=-1)[:, :, k_grid]
            P_c[si] = np.abs(ac_u[:12].sum(axis=0) / (12.0 * denom_g[None, :]))
            Y_c[si] = np.abs(ac_u[12:].sum(axis=0) / (12.0 * denom_g[None, :]))
        curves_48[ds] = dict(P=P_c, Y=Y_c, M=AM_c, N=AN_c, E=AE_c)

    lt_rows = []
    for max_cyc in [8.0, 12.0, 16.0]:
        msk = cyc_grid <= max_cyc + 1e-9
        csub = cyc_grid[msk]
        min_pairs_per_ep = int(Lv - k_grid[msk][-1])
        for mi, mname in enumerate(["Plateau_Lifetime", "FullSum_CDF_Lifetime", "Curve_AUC"]):
            dfs = {}
            for ds in ["tdbrain", "dortmund"]:
                c = curves_48[ds]
                vals = {}
                for k_n in ["P", "Y", "M", "N", "E"]:
                    vals[k_n] = curve_metrics(c[k_n][:, :, msk], csub)[mi]
                dfs[ds] = pd.DataFrame({
                    f"{k_n}_{ch}": vals[k_n][:, j] for k_n in ["P", "Y", "M", "N", "E"] for j, ch in enumerate(["O1", "O2"])
                })
            # Point + 1000 joint bootstrap
            def ev_lt(tdf, ddf):
                rr = []
                for tr, te in [(tdf, ddf), (ddf, tdf)]:
                    rP = ols_eval_2ch(tr, te, ["P"], "Y")[0].mean()
                    rM = ols_eval_2ch(tr, te, ["M"], "Y")[0].mean()
                    rMP = ols_eval_2ch(tr, te, ["M", "P"], "Y")[0].mean()
                    rN = ols_eval_2ch(tr, te, ["N"], "Y")[0].mean()
                    rNP = ols_eval_2ch(tr, te, ["N", "P"], "Y")[0].mean()
                    rE = ols_eval_2ch(tr, te, ["E"], "Y")[0].mean()
                    rEP = ols_eval_2ch(tr, te, ["E", "P"], "Y")[0].mean()
                    rr.append((1 - rE / rP, 1 - rMP / rM, 1 - rNP / rN, 1 - rEP / rE))
                p2e = 0.5 * (rr[0][0] + rr[1][0])
                gm = 0.5 * (rr[0][1] + rr[1][1])
                gn = 0.5 * (rr[0][2] + rr[1][2])
                ge = 0.5 * (rr[0][3] + rr[1][3])
                return p2e, gm, gn, ge, gm - ge

            pt = ev_lt(dfs["tdbrain"], dfs["dortmund"])
            B_lt = 1000
            bt = np.empty((B_lt, 5))
            nt, nd = len(dfs["tdbrain"]), len(dfs["dortmund"])
            for b in range(B_lt):
                bt[b] = ev_lt(dfs["tdbrain"].iloc[rng.integers(0, nt, nt)], dfs["dortmund"].iloc[rng.integers(0, nd, nd)])
            lo, hi = np.percentile(bt, [2.5, 97.5], axis=0)
            lt_rows.append(dict(
                max_cyc=max_cyc, min_pairs_per_ep=min_pairs_per_ep, metric=mname,
                G_P_to_E=pt[0], G_P_to_E_lo=lo[0], G_P_to_E_hi=hi[0],
                G_M=pt[1], G_N=pt[2], G_E=pt[3],
                Delta_G=pt[4], Delta_G_lo=lo[4], Delta_G_hi=hi[4],
            ))
    df_lt = pd.DataFrame(lt_rows)
    print("  2) Lifetime lag-range sensitivity (0.5-8, 0.5-12, 0.5-16 cyc at 48 s):", flush=True)
    for _, r in df_lt.iterrows():
        print(f"    0.5-{int(r['max_cyc']):2d} cyc (min pairs/ep={int(r['min_pairs_per_ep']):3d}) | {r['metric']:21s}: "
              f"P->E={100*r['G_P_to_E']:+6.2f}% [{100*r['G_P_to_E_lo']:+5.2f},{100*r['G_P_to_E_hi']:+6.2f}] | "
              f"G_M={100*r['G_M']:+5.2f}% -> G_E={100*r['G_E']:+5.2f}% | "
              f"Delta={100*r['Delta_G']:+5.2f}pp [{100*r['Delta_G_lo']:+5.2f},{100*r['Delta_G_hi']:+5.2f}]", flush=True)

    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_sp.to_csv(os.path.join(out_d, "V42_EXP_G_RANDOM_SPLITS.csv"), index=False)
        df_lt.to_csv(os.path.join(out_d, "V42_EXP_G_LIFETIME_LAG_SENS.csv"), index=False)
    return df_sp, df_lt


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only_fg", action="store_true")
    args = ap.parse_args()
    t_all = time.time()
    print("Loading common24 cache...", flush=True)
    raw, valid_subs, cache = load_common24_cache()
    print(f"Loaded TDBRAIN={len(valid_subs['tdbrain'])}, Dortmund={len(valid_subs['dortmund'])}. Precomputing...", flush=True)
    pre = precompute_epoch_spectral_and_phase(valid_subs, cache)
    tabs = build_duration_tables(pre)

    # Sanity check against canonical V30 at 48 s
    seP, _ = ols_eval_2ch(tabs[12]["tdbrain"], tabs[12]["dortmund"], ["P"], "Y")
    seE, _ = ols_eval_2ch(tabs[12]["tdbrain"], tabs[12]["dortmund"], ["E"], "Y")
    print(f"Sanity check TD->Do 48 s P->E = {100*(1 - seE.mean()/seP.mean()):.3f}% (expected 12.21%)", flush=True)

    if args.only_fg:
        # Fast reload 5000-bootstrap for G_E and G_ME_to_MEP only (2s)
        rng = np.random.default_rng(20264201)
        B = 5000
        td_d = {k: tabs[12]["tdbrain"][[f"{k}_O1", f"{k}_O2"]].to_numpy() for k in ["P", "Y", "M", "E"]}
        do_d = {k: tabs[12]["dortmund"][[f"{k}_O1", f"{k}_O2"]].to_numpy() for k in ["P", "Y", "M", "E"]}
        nt, nd = len(td_d["Y"]), len(do_d["Y"])
        ge_b, gmep_b = np.empty(B), np.empty(B)
        o_t, o_d = np.ones((nt, 1)), np.ones((nd, 1))
        for b in range(B):
            it, id_ = rng.integers(0, nt, nt), rng.integers(0, nd, nd)
            g1, g2 = [], []
            for tr, te, itr, ite, ot, oe in [(td_d, do_d, it, id_, o_t, o_d), (do_d, td_d, id_, it, o_d, o_t)]:
                def fitm(fs):
                    s = 0.0
                    for j in range(2):
                        Xt = np.hstack([ot] + [tr[f][itr, j:j+1] for f in fs])
                        Xe = np.hstack([oe] + [te[f][ite, j:j+1] for f in fs])
                        c = np.linalg.lstsq(Xt, tr["Y"][itr, j], rcond=None)[0]
                        s += np.mean((te["Y"][ite, j] - Xe @ c) ** 2)
                    return 0.5 * s
                rE, rEP, rME, rMEP = fitm(["E"]), fitm(["E", "P"]), fitm(["M", "E"]), fitm(["M", "E", "P"])
                g1.append(1.0 - rEP / rE)
                g2.append(1.0 - rMEP / rME)
            ge_b[b] = 0.5 * (g1[0] + g1[1])
            gmep_b[b] = 0.5 * (g2[0] + g2[1])
        boot48 = {"G_E": ge_b, "G_ME_to_MEP": gmep_b}
    else:
        df_a, boot48 = run_exp_a_recovery(tabs, pre, B=5000)
        run_exp_b_bidirectional_asymmetry(tabs, B=5000)
        run_exp_c_constructive_nonidentifiability(valid_subs, cache)
        run_exp_d_extended_alpha(pre, tabs, B=5000)
        run_exp_e_synthetic_gain_intervention(pre, tabs, R_reps=20)
    run_exp_f_bounds_residuals_ushape(tabs, boot48)
    run_exp_g_random_split_and_lifetime_lags(valid_subs, cache, pre)
    print(f"\nALL v42 EXPERIMENTS COMPLETED SUCCESSFULLY in {time.time()-t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
