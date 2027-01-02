# -*- coding: utf-8 -*-
"""v30 audited exact 4-step spectral averaging decomposition, covariance identity,
log-PSD comparison, ME/MEP models, burstiness stratification, and outlier-trimming audit.

Canonical common24 cohort (valid_24 == True: TDBRAIN 570, Dortmund 606).
Fixes v28 valid_24 omission bug and adds full 5,000 joint both-cohort bootstrap CIs.
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from scipy.fft import rfft

HERE = os.path.dirname(os.path.abspath(__file__))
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


def compute_subject_estimators():
    h = morlet_kernel(FS, F0, omega0=OMEGA)
    H = np.fft.fft(h, n=T)
    kk = np.rint(CYC * FS / F0).astype(int)
    kk = kk[kk < T]
    ML = (CYC[:len(kk)] >= 0.5) & (CYC[:len(kk)] <= 5.0)
    freqs = np.fft.rfftfreq(T, d=1.0 / FS)
    H2 = np.abs(H[:len(freqs)]) ** 2

    rows = []
    max_identity_err = 0.0
    t0 = time.time()
    cnt = 0

    for ds in ["tdbrain", "dortmund"]:
        cache_dir = os.path.join(RES_PROJ, f"cache_{ds}")
        for fn in sorted(os.listdir(cache_dir)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(os.path.join(cache_dir, fn), allow_pickle=True)
            d = z["data"].astype(float)
            if d.ndim != 3 or d.shape[-1] != T or d.shape[0] < 12:
                continue
            sub = str(z["subject"])
            cnt += 1
            A = d[:12]  # (12, 2, T)

            # Positive-frequency effective spectra W_e(f) = |X_e(f)|^2 |H(f)|^2
            X = rfft(A, axis=-1)  # (12, 2, nf)
            nf = X.shape[-1]
            W = (np.abs(X) ** 2) * H2[None, None, :]  # (12, 2, nf)

            # One-sided complex autocorrelation per epoch via complex ifft
            G = np.zeros((12, 2, T), dtype=complex)
            G[:, :, :nf] = W
            ac = np.fft.ifft(G, axis=-1)  # (12, 2, T)
            E_pow = np.real(ac[:, :, 0])  # proportional to total filtered epoch power (12, 2)
            rho = ac[:, :, kk] / E_pow[:, :, None]  # (12, 2, L)
            ab = np.abs(rho)
            F1_ep = gaussian_C1(ab)  # (12, 2, L)
            phase_dir = np.where(ab > 1e-15, rho / np.maximum(ab, 1e-15), 0.0)
            M_ep = phase_dir * F1_ep  # (12, 2, L) complex circular moment per epoch

            # Epoch-level spectral centroid (Hz)
            W_sum = np.maximum(W.sum(axis=-1), 1e-30)
            f_cent = (W * freqs[None, None, :]).sum(axis=-1) / W_sum  # (12, 2)
            mean_ab_ep = ab[:, :, ML].mean(axis=-1)  # (12, 2)

            # Precompute log-W for geometric-mean PSD (avoid log(0) with small floor relative to scale)
            logW = np.log(np.maximum(W, 1e-30))

            for n in NVALS:
                E_n = E_pow[:n]  # (n, 2)
                rho_n = rho[:n]  # (n, 2, L)
                M_n = M_ep[:n]
                F1_n = F1_ep[:n]

                # 1. A_M: power-weighted mean PSD
                w_e = E_n / np.sum(E_n, axis=0, keepdims=True)  # (n, 2)
                rho_M = np.sum(w_e[:, :, None] * rho_n, axis=0)  # (2, L)
                A_M_curve = gaussian_C1(np.abs(rho_M))

                # 2. A_N: equal-weight (power-normalized) mean PSD
                rho_N = np.mean(rho_n, axis=0)  # (2, L)
                A_N_curve = gaussian_C1(np.abs(rho_N))

                # Verify exact covariance identity: rho_M - rho_N == Cov_e(E_e, rho_e) / mean(E_e)
                E_bar = np.mean(E_n, axis=0, keepdims=True)  # (1, 2)
                cov_exact = np.mean((E_n - E_bar)[:, :, None] * rho_n, axis=0) / E_bar[0, :, None]
                id_err = np.max(np.abs((rho_M - rho_N) - cov_exact))
                if id_err > max_identity_err:
                    max_identity_err = float(id_err)

                # Projected covariance shift onto direction of rho_N (first-order effect on |rho_M| - |rho_N|)
                dir_N = np.where(np.abs(rho_N) > 1e-15, rho_N / np.maximum(np.abs(rho_N), 1e-15), 0.0)
                cov_proj = np.real(cov_exact * np.conj(dir_N))  # (2, L)

                # 3. A_E: epoch-wise complex circular moment pooling
                A_E_curve = np.abs(np.mean(M_n, axis=0))

                # 4. A_mag: epoch-wise incoherent magnitude average (no complex frequency dephasing)
                A_mag_curve = np.mean(F1_n, axis=0)

                # 5. A_log: geometric-mean (dB-averaged) PSD
                W_geom = np.exp(np.mean(logW[:n], axis=0))  # (2, nf)
                G_log = np.zeros((2, T), dtype=complex)
                G_log[:, :nf] = W_geom
                ac_log = np.fft.ifft(G_log, axis=-1)
                rho_log = ac_log[:, kk] / ac_log[:, 0:1]
                A_log_curve = gaussian_C1(np.abs(rho_log))

                # Mechanistic diagnostics
                E_std = np.std(E_n, axis=0)
                E_mean = np.mean(E_n, axis=0)
                E_cv = E_std / np.maximum(E_mean, 1e-30)
                E_max_ratio = np.max(E_n, axis=0) / np.maximum(E_mean, 1e-30)
                f_std = np.std(f_cent[:n], axis=0)

                for c in [0, 1]:
                    if n >= 3 and np.std(E_n[:, c]) > 1e-30 and np.std(mean_ab_ep[:n, c]) > 1e-30:
                        corr_er = float(np.corrcoef(E_n[:, c], mean_ab_ep[:n, c])[0, 1])
                    else:
                        corr_er = np.nan
                    rows.append(dict(
                        dataset=ds,
                        subject=sub,
                        channel=("O1", "O2")[c],
                        n_epochs=n,
                        A_M_check=float(np.mean(A_M_curve[c, ML])),
                        A_log=float(np.mean(A_log_curve[c, ML])),
                        A_N=float(np.mean(A_N_curve[c, ML])),
                        A_E_check=float(np.mean(A_E_curve[c, ML])),
                        A_mag=float(np.mean(A_mag_curve[c, ML])),
                        E_mean=float(E_mean[c]),
                        E_cv=float(E_cv[c]),
                        E_max_ratio=float(E_max_ratio[c]),
                        cov_E_rho_proj=float(np.mean(cov_proj[c, ML])),
                        d_absrho_MN=float(np.mean(np.abs(rho_M[c, ML]) - np.abs(rho_N[c, ML]))),
                        corr_E_absrho=corr_er,
                        f_cent_std=float(f_std[c]),
                    ))
        print(f"computed {ds} ({cnt} total, {time.time()-t0:.1f}s)", flush=True)

    print(f"EXACT COVARIANCE IDENTITY max |rho_M - rho_N - Cov(E,rho)/Ebar| = {max_identity_err:.3e}", flush=True)
    df_new = pd.DataFrame(rows)
    base = pd.read_csv(os.path.join(RES_V13, "ANALYTIC_DURATION_RAW.csv"))
    merged = base.merge(df_new, on=["dataset", "subject", "channel", "n_epochs"], how="left")

    # Sanity check against canonical ANALYTIC_DURATION_RAW.csv
    err_M = np.max(np.abs(merged["A_M_check"] - merged["A_psdpool"]))
    err_E = np.max(np.abs(merged["A_E_check"] - merged["A_complex"]))
    print(f"SANITY CHECK vs ANALYTIC_DURATION_RAW.csv: max|A_M - A_psdpool|={err_M:.3e}, max|A_E - A_complex|={err_E:.3e}", flush=True)
    assert err_M < 1e-12 and err_E < 1e-12, f"Mismatch: {err_M}, {err_E}"

    # Save enriched raw CSV
    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        merged.to_csv(os.path.join(out_dir, "V30_DECOMPOSITION_RAW.csv"), index=False)
    return merged


def pivot_df(df, ds, n):
    g = df[(df.dataset == ds) & (df.n_epochs == n)]
    cols = ["P_n", "Y_n", "Y_fixed", "S_n", "A_psdpool", "A_log", "A_N", "A_complex", "A_mag",
            "E_cv", "E_max_ratio", "cov_E_rho_proj", "d_absrho_MN", "corr_E_absrho", "f_cent_std"]
    ren = {
        "P_n": "P", "Y_n": "Y", "Y_fixed": "Yf", "S_n": "S",
        "A_psdpool": "M", "A_log": "L", "A_N": "N", "A_complex": "E", "A_mag": "G",
        "E_cv": "Ecv", "E_max_ratio": "Emax", "cov_E_rho_proj": "Cov",
        "d_absrho_MN": "dRho", "corr_E_absrho": "CorrER", "f_cent_std": "Fstd"
    }
    out = {}
    for ch in ["O1", "O2"]:
        h = g[g.channel == ch].set_index("subject")[cols].rename(columns={k: f"{v}_{ch}" for k, v in ren.items()})
        out[ch] = h
    return out["O1"].join(out["O2"], how="inner").reset_index()


MODELS_FULL = [
    ("P", ["P"]),
    ("M", ["M"]),
    ("L", ["L"]),
    ("N", ["N"]),
    ("E", ["E"]),
    ("G", ["G"]),
    ("MP", ["M", "P"]),
    ("LP", ["L", "P"]),
    ("NP", ["N", "P"]),
    ("EP", ["E", "P"]),
    ("GP", ["G", "P"]),
    ("ME", ["M", "E"]),
    ("MEP", ["M", "E", "P"]),
    ("MN", ["M", "N"]),
    ("MNP", ["M", "N", "P"]),
]


def eval_models(tr, te, n, y_prefix="Y"):
    # At n=1 (4s), M == L == N == E == G; avoid collinearity in ME/MEP/MN/MNP by falling back to E/EP
    losses = {}
    abs_err = {}
    Y = te[[f"{y_prefix}_O1", f"{y_prefix}_O2"]].to_numpy()
    for name, feats in MODELS_FULL:
        use_feats = feats
        if n == 1 and name in ("ME", "MN"):
            use_feats = ["E"]
        elif n == 1 and name in ("MEP", "MNP"):
            use_feats = ["E", "P"]
        pr = np.zeros((len(te), 2))
        for j, ch in enumerate(["O1", "O2"]):
            ytr = tr[f"{y_prefix}_{ch}"].to_numpy()
            Xtr = np.column_stack([np.ones(len(tr))] + [tr[f"{f}_{ch}"].to_numpy() for f in use_feats])
            Xte = np.column_stack([np.ones(len(te))] + [te[f"{f}_{ch}"].to_numpy() for f in use_feats])
            coef = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
            pr[:, j] = Xte @ coef
        losses[name] = np.mean((Y - pr) ** 2, axis=1)
        abs_err[name] = np.mean(np.abs(Y - pr), axis=1)
    return losses, abs_err


def summarize_metrics(l):
    R = {k: float(v.mean()) for k, v in l.items()}
    g = lambda a, b: 1.0 - R[b] / R[a]
    G_M = g("M", "MP")
    G_L = g("L", "LP")
    G_N = g("N", "NP")
    G_E = g("E", "EP")
    G_G = g("G", "GP")
    return dict(
        R_P=R["P"], R_M=R["M"], R_L=R["L"], R_N=R["N"], R_E=R["E"], R_G=R["G"],
        R_ME=R["ME"], R_MEP=R["MEP"],
        G_P_to_M=g("P", "M"),
        G_P_to_L=g("P", "L"),
        G_P_to_N=g("P", "N"),
        G_P_to_E=g("P", "E"),
        G_P_to_G=g("P", "G"),
        G_M=G_M, G_L=G_L, G_N=G_N, G_E=G_E, G_G=G_G,
        G_ME_to_MEP=g("ME", "MEP"),
        G_E_to_ME=g("E", "ME"),
        G_M_to_L=g("M", "L"),
        G_M_to_N=g("M", "N"),
        G_N_to_E=g("N", "E"),
        G_M_to_E=g("M", "E"),
        Delta_M_N=G_M - G_N,
        Delta_N_E=G_N - G_E,
        Delta_M_E=G_M - G_E,
        Delta_M_L=G_M - G_L,
        Delta_L_E=G_L - G_E,
        Delta_common_MN=((R["M"] - R["MP"]) - (R["N"] - R["NP"])) / R["P"],
        Delta_common_NE=((R["N"] - R["NP"]) - (R["E"] - R["EP"])) / R["P"],
        Delta_common_ME=((R["M"] - R["MP"]) - (R["E"] - R["EP"])) / R["P"],
    )


def run_analysis(merged, B=5000):
    raw = merged[merged.valid_24].copy()
    print(f"STRICT common24 counts: tdbrain={raw[raw.dataset=='tdbrain'].subject.nunique()}, dortmund={raw[raw.dataset=='dortmund'].subject.nunique()}", flush=True)

    # 1. Point estimates across all 10 conditions (matched target Y_n) + fixed target (Y_fixed)
    conds = []
    point_rows = []
    fixed_rows = []
    mae_rows = []
    per_subj_48 = {}

    for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
        for n in NVALS:
            tr = pivot_df(raw, tr_ds, n)
            te = pivot_df(raw, te_ds, n)
            l, ae = eval_models(tr, te, n, "Y")
            m = summarize_metrics(l)
            conds.append(dict(train=tr_ds, test=te_ds, n=n, tr=tr, te=te))
            point_rows.append(dict(train=tr_ds, test=te_ds, n_epochs=n, duration_s=4*n, n_train=len(tr), n_test=len(te), **m))

            # MAE summary
            R_ae = {k: float(v.mean()) for k, v in ae.items()}
            mae_rows.append(dict(
                train=tr_ds, test=te_ds, n_epochs=n, duration_s=4*n,
                MAE_P_to_E=1.0 - R_ae["E"] / R_ae["P"],
                MAE_G_M=1.0 - R_ae["MP"] / R_ae["M"],
                MAE_G_N=1.0 - R_ae["NP"] / R_ae["N"],
                MAE_G_E=1.0 - R_ae["EP"] / R_ae["E"],
                MAE_Delta_ME=(1.0 - R_ae["MP"] / R_ae["M"]) - (1.0 - R_ae["EP"] / R_ae["E"]),
            ))

            # Fixed 4-s target Y_fixed
            lf, _ = eval_models(tr, te, n, "Yf")
            mf = summarize_metrics(lf)
            fixed_rows.append(dict(train=tr_ds, test=te_ds, n_epochs=n, duration_s=4*n, **mf))

            if n == 12:
                per_subj_48[(tr_ds, te_ds)] = (tr, te, l, ae)

    df_pt = pd.DataFrame(point_rows)
    df_fx = pd.DataFrame(fixed_rows)
    df_mae = pd.DataFrame(mae_rows)

    print("\n=== AUDITED common24 (570/606) 4-STEP DECOMPOSITION (avg both directions, %) ===", flush=True)
    cols_show = ["G_P_to_M", "G_P_to_L", "G_P_to_N", "G_P_to_E", "G_P_to_G",
                 "G_M", "G_L", "G_N", "G_E", "G_G", "Delta_M_N", "Delta_N_E", "Delta_M_E", "G_M_to_N", "G_N_to_E"]
    print((100.0 * df_pt.groupby("duration_s")[cols_show].mean()).round(3).to_string(), flush=True)
    print("\n10-condition pooled (%):", flush=True)
    print((100.0 * df_pt[cols_show + ["G_E_to_ME", "G_ME_to_MEP"]].mean()).round(3).to_string(), flush=True)

    print("\n=== MAE LOSS AUDIT (avg both directions, %) ===", flush=True)
    print((100.0 * df_mae.groupby("duration_s")[["MAE_P_to_E", "MAE_G_M", "MAE_G_N", "MAE_G_E", "MAE_Delta_ME"]].mean()).round(3).to_string(), flush=True)

    print("\n=== FIXED 4-s TARGET Y_fixed (avg both directions, %) ===", flush=True)
    print((100.0 * df_fx.groupby("duration_s")[["G_P_to_E", "G_M", "G_N", "G_E", "Delta_M_E"]].mean()).round(3).to_string(), flush=True)

    # 2. Full 5,000 joint both-cohort bootstrap (preserving subject indices across all durations)
    rng = np.random.default_rng(20263000)
    track_keys = [
        "G_P_to_M", "G_P_to_L", "G_P_to_N", "G_P_to_E", "G_P_to_G",
        "G_M", "G_L", "G_N", "G_E", "G_G", "G_E_to_ME", "G_ME_to_MEP",
        "G_M_to_L", "G_M_to_N", "G_N_to_E", "G_M_to_E",
        "Delta_M_N", "Delta_N_E", "Delta_M_E", "Delta_M_L", "Delta_L_E",
        "Delta_common_MN", "Delta_common_NE", "Delta_common_ME"
    ]
    boot_dur = {n: {k: np.empty(B) for k in track_keys} for n in NVALS}
    boot_all = {k: np.empty(B) for k in track_keys}
    boot_ge16 = {k: np.empty(B) for k in track_keys}

    t0 = time.time()
    # Pre-extract numpy arrays for blazing fast bootstrap
    fast_conds = []
    for c in conds:
        tr, te = c["tr"], c["te"]
        rec = dict(train=c["train"], test=c["test"], n=c["n"])
        for split_name, df_s in [("tr", tr), ("te", te)]:
            rec[split_name] = {
                ch: {col: df_s[f"{col}_{ch}"].to_numpy() for col in ["Y", "P", "M", "L", "N", "E", "G"]}
                for ch in ["O1", "O2"]
            }
        fast_conds.append(rec)

    def eval_fast(rec, idx_tr, idx_te):
        n = rec["n"]
        ntr = len(idx_tr)
        nte = len(idx_te)
        one_tr = np.ones(ntr)
        one_te = np.ones(nte)
        Yte = np.column_stack([rec["te"]["O1"]["Y"][idx_te], rec["te"]["O2"]["Y"][idx_te]])
        R = {}
        for name, feats in MODELS_FULL:
            use_feats = feats
            if n == 1 and name in ("ME", "MN"):
                use_feats = ["E"]
            elif n == 1 and name in ("MEP", "MNP"):
                use_feats = ["E", "P"]
            pr = np.empty((nte, 2))
            for j, ch in enumerate(["O1", "O2"]):
                dtr = rec["tr"][ch]
                dte = rec["te"][ch]
                ytr = dtr["Y"][idx_tr]
                Xtr = np.column_stack([one_tr] + [dtr[f][idx_tr] for f in use_feats])
                Xte = np.column_stack([one_te] + [dte[f][idx_te] for f in use_feats])
                # Solve normal equations directly (much faster than lstsq for small 2-4 col matrices)
                coef = np.linalg.solve(Xtr.T @ Xtr, Xtr.T @ ytr)
                pr[:, j] = Xte @ coef
            R[name] = float(np.mean((Yte - pr) ** 2))
        g = lambda a, b: 1.0 - R[b] / R[a]
        G_M, G_L, G_N, G_E, G_G = g("M", "MP"), g("L", "LP"), g("N", "NP"), g("E", "EP"), g("G", "GP")
        return dict(
            G_P_to_M=g("P", "M"), G_P_to_L=g("P", "L"), G_P_to_N=g("P", "N"),
            G_P_to_E=g("P", "E"), G_P_to_G=g("P", "G"),
            G_M=G_M, G_L=G_L, G_N=G_N, G_E=G_E, G_G=G_G,
            G_E_to_ME=g("E", "ME"), G_ME_to_MEP=g("ME", "MEP"),
            G_M_to_L=g("M", "L"), G_M_to_N=g("M", "N"), G_N_to_E=g("N", "E"), G_M_to_E=g("M", "E"),
            Delta_M_N=G_M - G_N, Delta_N_E=G_N - G_E, Delta_M_E=G_M - G_E,
            Delta_M_L=G_M - G_L, Delta_L_E=G_L - G_E,
            Delta_common_MN=((R["M"] - R["MP"]) - (R["N"] - R["NP"])) / R["P"],
            Delta_common_NE=((R["N"] - R["NP"]) - (R["E"] - R["EP"])) / R["P"],
            Delta_common_ME=((R["M"] - R["MP"]) - (R["E"] - R["EP"])) / R["P"],
        )

    for b in range(B):
        it = rng.integers(0, 570, 570)
        idd = rng.integers(0, 606, 606)
        im = {"tdbrain": it, "dortmund": idd}
        acc_dur = {n: {k: [] for k in track_keys} for n in NVALS}
        acc_all = {k: [] for k in track_keys}
        acc_ge16 = {k: [] for k in track_keys}
        for rec in fast_conds:
            res = eval_fast(rec, im[rec["train"]], im[rec["test"]])
            n = rec["n"]
            for k in track_keys:
                v = res[k]
                acc_dur[n][k].append(v)
                acc_all[k].append(v)
                if n >= 4:
                    acc_ge16[k].append(v)
        for n in NVALS:
            for k in track_keys:
                boot_dur[n][k][b] = np.mean(acc_dur[n][k])
        for k in track_keys:
            boot_all[k][b] = np.mean(acc_all[k])
            boot_ge16[k][b] = np.mean(acc_ge16[k])
        if (b + 1) % 1000 == 0:
            print(f"bootstrap {b+1}/{B} ({time.time()-t0:.1f}s)", flush=True)

    ci_rows = []
    for n in NVALS:
        sub_pt = df_pt[df_pt.n_epochs == n]
        for k in track_keys:
            ci_rows.append(dict(
                scope=f"dur_{4*n}s", n_epochs=n, duration_s=4*n, metric=k,
                point=float(sub_pt[k].mean()),
                ci_lo=float(np.percentile(boot_dur[n][k], 2.5)),
                ci_hi=float(np.percentile(boot_dur[n][k], 97.5)),
            ))
    for scope, sub_pt, bdict in [("pooled_all", df_pt, boot_all), ("pooled_ge16s", df_pt[df_pt.n_epochs >= 4], boot_ge16)]:
        for k in track_keys:
            ci_rows.append(dict(
                scope=scope, n_epochs=-1, duration_s=-1, metric=k,
                point=float(sub_pt[k].mean()),
                ci_lo=float(np.percentile(bdict[k], 2.5)),
                ci_hi=float(np.percentile(bdict[k], 97.5)),
            ))
    df_ci = pd.DataFrame(ci_rows)

    print("\n=== 48-s BOOTSTRAP CIs (5,000 joint both-cohort, %) ===", flush=True)
    s48 = df_ci[df_ci.scope == "dur_48s"].copy()
    for c in ["point", "ci_lo", "ci_hi"]:
        s48[c] = (100.0 * s48[c]).round(3)
    print(s48[["metric", "point", "ci_lo", "ci_hi"]].to_string(index=False), flush=True)

    print("\n=== POOLED ALL 10 CONDITIONS BOOTSTRAP CIs (%) ===", flush=True)
    sall = df_ci[df_ci.scope == "pooled_all"].copy()
    for c in ["point", "ci_lo", "ci_hi"]:
        sall[c] = (100.0 * sall[c]).round(3)
    print(sall[["metric", "point", "ci_lo", "ci_hi"]].to_string(index=False), flush=True)

    # 3. Mechanistic Diagnostics at 48 s: Covariance Identity, Burstiness Quartiles, Outlier Trimming
    mech_rows = []
    # 3a. Subject-level correlation of (A_M - A_N) with cov_E_rho_proj and E_cv
    r48 = raw[raw.n_epochs == 12].copy()
    r48["d_AM_AN"] = r48["A_psdpool"] - r48["A_N"]
    for ds in ["tdbrain", "dortmund"]:
        g = r48[r48.dataset == ds]
        corr_cov = np.corrcoef(g["d_AM_AN"], g["cov_E_rho_proj"])[0, 1]
        corr_drho = np.corrcoef(g["d_AM_AN"], g["d_absrho_MN"])[0, 1]
        corr_ecv = np.corrcoef(np.abs(g["d_AM_AN"]), g["E_cv"])[0, 1]
        mean_corr_er = g["corr_E_absrho"].mean()
        frac_pos_er = (g["corr_E_absrho"] > 0).mean()
        frac_AM_gt_AN = (g["d_AM_AN"] > 0).mean()
        print(f"\n[48s Mechanism {ds}] corr(A_M-A_N, Cov_proj)={corr_cov:.4f}, corr(A_M-A_N, |rhoM|-|rhoN|)={corr_drho:.4f}, "
              f"corr(|A_M-A_N|, E_cv)={corr_ecv:.4f}, mean corr(E_e,|rho_e|)={mean_corr_er:.4f} (frac>0: {frac_pos_er:.3f}), "
              f"frac(A_M>A_N)={frac_AM_gt_AN:.3f}, mean(A_M-A_N)={g['d_AM_AN'].mean():.4f}", flush=True)

    # 3b. Burstiness quartile stratification (strictly spectral split-A E_cv and |A_M - A_N|)
    strat_rows = []
    for strat_var in ["Ecv_mean", "abs_MN_mean"]:
        for q_idx in range(4):
            vals_dir = []
            for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
                tr, te, l, _ = per_subj_48[(tr_ds, te_ds)]
                if strat_var == "Ecv_mean":
                    score = 0.5 * (te["Ecv_O1"].to_numpy() + te["Ecv_O2"].to_numpy())
                else:
                    score = 0.5 * (np.abs(te["M_O1"] - te["N_O1"]).to_numpy() + np.abs(te["M_O2"] - te["N_O2"]).to_numpy())
                edges = np.quantile(score, [0.0, 0.25, 0.5, 0.75, 1.0])
                if q_idx < 3:
                    mask = (score >= edges[q_idx]) & (score < edges[q_idx + 1])
                else:
                    mask = (score >= edges[q_idx]) & (score <= edges[q_idx + 1])
                gm = 1.0 - l["MP"][mask].mean() / l["M"][mask].mean()
                gn = 1.0 - l["NP"][mask].mean() / l["N"][mask].mean()
                ge = 1.0 - l["EP"][mask].mean() / l["E"][mask].mean()
                gp_e = 1.0 - l["E"][mask].mean() / l["P"][mask].mean()
                vals_dir.append((gm, gn, ge, gm - ge, gp_e, int(mask.sum()), float(score[mask].mean())))
            arr = np.array(vals_dir)
            strat_rows.append(dict(
                strat_by=strat_var, quartile=f"Q{q_idx+1}",
                n_test_avg=arr[:, 5].mean(), score_mean=arr[:, 6].mean(),
                G_M=arr[:, 0].mean(), G_N=arr[:, 1].mean(), G_E=arr[:, 2].mean(),
                Delta_G=arr[:, 3].mean(), G_P_to_E=arr[:, 4].mean(),
            ))
    df_strat = pd.DataFrame(strat_rows)
    print("\n=== 48-s QUARTILE STRATIFICATION BY SPECTRAL BURSTINESS (avg both directions, %) ===", flush=True)
    ds_show = df_strat.copy()
    for c in ["G_M", "G_N", "G_E", "Delta_G", "G_P_to_E"]:
        ds_show[c] = (100.0 * ds_show[c]).round(2)
    ds_show["score_mean"] = ds_show["score_mean"].round(4)
    print(ds_show.to_string(index=False), flush=True)

    # 3c. Outlier / high-CV trimming audit at 48 s (trim top 1%, 5%, 10% highest E_cv subjects from BOTH train and test, refitting models)
    trim_rows = []
    for pct in [0, 1, 5, 10]:
        vals_dir = []
        for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
            tr, te, _, _ = per_subj_48[(tr_ds, te_ds)]
            if pct == 0:
                tr_sub, te_sub = tr, te
            else:
                tr_sc = 0.5 * (tr["Ecv_O1"] + tr["Ecv_O2"])
                te_sc = 0.5 * (te["Ecv_O1"] + te["Ecv_O2"])
                tr_sub = tr[tr_sc <= np.percentile(tr_sc, 100 - pct)].reset_index(drop=True)
                te_sub = te[te_sc <= np.percentile(te_sc, 100 - pct)].reset_index(drop=True)
            lt, _ = eval_models(tr_sub, te_sub, 12, "Y")
            mt = summarize_metrics(lt)
            vals_dir.append((mt["G_M"], mt["G_N"], mt["G_E"], mt["Delta_M_E"], mt["G_P_to_E"], len(te_sub)))
        arr = np.array(vals_dir)
        trim_rows.append(dict(
            trim_top_Ecv_pct=pct, n_test_avg=arr[:, 5].mean(),
            G_M=arr[:, 0].mean(), G_N=arr[:, 1].mean(), G_E=arr[:, 2].mean(),
            Delta_G=arr[:, 3].mean(), G_P_to_E=arr[:, 4].mean(),
        ))
    df_trim = pd.DataFrame(trim_rows)
    print("\n=== 48-s OUTLIER TRIMMING AUDIT (remove top X% E_cv from train & test, refit, %) ===", flush=True)
    dt_show = df_trim.copy()
    for c in ["G_M", "G_N", "G_E", "Delta_G", "G_P_to_E"]:
        dt_show[c] = (100.0 * dt_show[c]).round(2)
    print(dt_show.to_string(index=False), flush=True)

    # Save all canonical CSV outputs to both V13 04_results and project results
    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        df_pt.to_csv(os.path.join(out_dir, "V30_DECOMPOSITION_POINT.csv"), index=False)
        df_ci.to_csv(os.path.join(out_dir, "V30_DECOMPOSITION_CI.csv"), index=False)
        df_fx.to_csv(os.path.join(out_dir, "V30_FIXED_TARGET_POINT.csv"), index=False)
        df_mae.to_csv(os.path.join(out_dir, "V30_MAE_AUDIT.csv"), index=False)
        df_strat.to_csv(os.path.join(out_dir, "V30_BURSTINESS_STRATIFICATION.csv"), index=False)
        df_trim.to_csv(os.path.join(out_dir, "V30_OUTLIER_TRIMMING.csv"), index=False)
    print("\nSaved V30 canonical CSVs.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=5000)
    args = ap.parse_args()
    merged = compute_subject_estimators()
    run_analysis(merged, B=args.B)
