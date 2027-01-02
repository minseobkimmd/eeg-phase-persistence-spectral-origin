# -*- coding: utf-8 -*-
"""v31 exact ground-truth zero-phase-information causal proof:
Part A: Empirical-spectrum zero-phase-information twin of TDBRAIN (570) + Dortmund (606)
        (every epoch in split A & split B independently Fourier-phase-randomized, R=10 realizations).
        True cross-split phase-specific information is IDENTICALLY ZERO by construction.
Part B: Pure parametric Gaussian generative model across 4 controlled regimes
        (Stationary, Power-SNR Bursting, Pure Bandwidth Fluctuation, Pure Frequency Drift).
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from scipy.fft import rfft, irfft, fft, ifft, next_fast_len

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
from pacf_core_v7 import FS, CYCLES_COMMON, morlet_kernel, gaussian_C1, filter_valid_batch, unit_phasors

T = 2000
F0 = 10.0
OMEGA = 7.5
CYC = CYCLES_COMMON
NVALS = [1, 2, 4, 8, 12]


def pooled_c1_by_n(d, h, k, ML):
    """d: (12, C, T) real epochs -> dict n -> (C,) mean C1 over short lags ML."""
    W = filter_valid_batch(d, h)
    u, _ = unit_phasors(W)
    Lv = u.shape[-1]
    nfft = next_fast_len(2 * Lv)
    F = fft(u, n=nfft, axis=-1)
    ac = ifft(F * np.conj(F), axis=-1)[:, :, :Lv]  # (12, C, Lv)
    csum = np.cumsum(ac, axis=0)  # (12, C, Lv)
    denom_base = (Lv - k).astype(float)
    out = {}
    for n in NVALS:
        curve = np.abs(csum[n - 1][:, k] / (float(n) * denom_base[None, :]))
        out[n] = curve[:, ML].mean(axis=1)  # (C,)
    return out


def eval_external_pair(tr_df, te_df, n):
    """Evaluate external transfer P, M, N, E, MP, NP, EP on O1/O2."""
    models = [("P", ["P"]), ("M", ["M"]), ("N", ["N"]), ("E", ["E"]),
              ("MP", ["M", "P"]), ("NP", ["N", "P"]), ("EP", ["E", "P"])]
    Y = te_df[["Y_O1", "Y_O2"]].to_numpy()
    R = {}
    for name, feats in models:
        pr = np.empty((len(te_df), 2))
        for j, ch in enumerate(["O1", "O2"]):
            ytr = tr_df[f"Y_{ch}"].to_numpy()
            Xtr = np.column_stack([np.ones(len(tr_df))] + [tr_df[f"{f}_{ch}"].to_numpy() for f in feats])
            Xte = np.column_stack([np.ones(len(te_df))] + [te_df[f"{f}_{ch}"].to_numpy() for f in feats])
            coef = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
            pr[:, j] = Xte @ coef
        R[name] = float(np.mean((Y - pr) ** 2))
    g = lambda a, b: 1.0 - R[b] / R[a]
    G_M, G_N, G_E = g("M", "MP"), g("N", "NP"), g("E", "EP")
    return dict(
        R_P=R["P"], R_M=R["M"], R_N=R["N"], R_E=R["E"],
        G_P_to_M=g("P", "M"), G_P_to_N=g("P", "N"), G_P_to_E=g("P", "E"),
        G_M=G_M, G_N=G_N, G_E=G_E,
        Delta_M_N=G_M - G_N, Delta_N_E=G_N - G_E, Delta_M_E=G_M - G_E,
        G_M_to_N=g("M", "N"), G_N_to_E=g("N", "E"), G_M_to_E=g("M", "E"),
    )


def run_part_a_empirical_zero_phase(R_reps=10):
    print(f"\n=== PART A: Empirical-Spectrum Zero-Phase-Information Null (R={R_reps} realizations) ===", flush=True)
    # Load valid_24 subject list and canonical A_M, A_N, A_E from V30_DECOMPOSITION_RAW.csv
    v30 = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    v30 = v30[v30.valid_24].copy()
    valid_subs = {ds: set(v30[v30.dataset == ds]["subject"].astype(str).unique()) for ds in ["tdbrain", "dortmund"]}
    print(f"Loaded common24 valid subjects: tdbrain={len(valid_subs['tdbrain'])}, dortmund={len(valid_subs['dortmund'])}", flush=True)

    # Pre-extract A_M, A_N, A_E lookup per (ds, n, subject, ch)
    spec_lookup = {}
    for ds in ["tdbrain", "dortmund"]:
        for n in NVALS:
            g = v30[(v30.dataset == ds) & (v30.n_epochs == n)]
            hs = {}
            for ch in ["O1", "O2"]:
                h_df = g[g.channel == ch].set_index("subject")[["A_psdpool", "A_N", "A_complex"]].rename(
                    columns={"A_psdpool": f"M_{ch}", "A_N": f"N_{ch}", "A_complex": f"E_{ch}"}
                )
                hs[ch] = h_df
            spec_lookup[(ds, n)] = hs["O1"].join(hs["O2"], how="inner")

    h = morlet_kernel(FS, F0, omega0=OMEGA)
    Lv = T - len(h) + 1
    k = np.rint(CYC * FS / F0).astype(int)
    k = k[k < Lv]
    ML = (CYC[:len(k)] >= 0.5) & (CYC[:len(k)] <= 5.0)
    nfft_conv = next_fast_len(T + len(h) - 1)
    H_conv = fft(h, n=nfft_conv)
    nfft_ac = next_fast_len(2 * Lv)
    denom_base = (Lv - k).astype(float)

    # Accumulate P_null and Y_null for each (r, ds, n): dict -> arrays aligned with subject list
    t0 = time.time()
    rng = np.random.default_rng(20263100)

    # Store per-ds ordered subject lists and P_null[r][ds][n] of shape (N_sub, 2)
    sub_order = {ds: sorted(list(valid_subs[ds])) for ds in ["tdbrain", "dortmund"]}
    sub_idx = {ds: {s: i for i, s in enumerate(sub_order[ds])} for ds in ["tdbrain", "dortmund"]}
    P_null = {r: {ds: {n: np.full((len(sub_order[ds]), 2), np.nan) for n in NVALS} for ds in ["tdbrain", "dortmund"]} for r in range(R_reps)}
    Y_null = {r: {ds: {n: np.full((len(sub_order[ds]), 2), np.nan) for n in NVALS} for ds in ["tdbrain", "dortmund"]} for r in range(R_reps)}

    for ds in ["tdbrain", "dortmund"]:
        cache_dir = os.path.join(RES_PROJ, f"cache_{ds}")
        cnt = 0
        for fn in sorted(os.listdir(cache_dir)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(os.path.join(cache_dir, fn), allow_pickle=True)
            sub = str(z["subject"])
            if sub not in sub_idx[ds]:
                continue
            si = sub_idx[ds][sub]
            d = z["data"].astype(float)
            assert d.shape[0] >= 24, f"Subject {sub} has <24 epochs!"
            # Split A = first 12, Split B = last 12 (reversed order for cumulative B[-n:] -> use d[-12:][::-1] so first n == last n!)
            A = d[:12]          # (12, 2, T)
            B_rev = d[-12:][::-1]  # (12, 2, T): B_rev[:n] has the exact same epochs as B[-n:]!
            AB = np.concatenate([A, B_rev], axis=0)  # (24, 2, T)
            X = rfft(AB, axis=-1)  # (24, 2, nf)
            nf = X.shape[-1]

            # Vectorize across all R_reps at once: (R, 24, 2, nf) -> (R*24, 2, T)
            phi = rng.uniform(0.0, 2.0 * np.pi, size=(R_reps, 24, nf))
            rot = np.exp(1j * phi)
            rot[:, :, 0] = 1.0
            rot[:, :, -1] = 1.0
            X_rand = X[None, :, :, :] * rot[:, :, None, :]  # (R, 24, 2, nf)
            x_rand = irfft(X_rand, n=T, axis=-1).reshape(R_reps * 24, 2, T)

            # Valid Morlet convolution
            Xf = fft(x_rand, n=nfft_conv, axis=-1)
            W = ifft(Xf * H_conv[None, None, :], axis=-1)[:, :, len(h) - 1:len(h) - 1 + Lv]
            mag = np.abs(W)
            u = np.where(mag > 1e-15, W / np.maximum(mag, 1e-15), 0.0)

            # Autocorrelation
            Fu = fft(u, n=nfft_ac, axis=-1)
            ac = ifft(Fu * np.conj(Fu), axis=-1)[:, :, :Lv]  # (R*24, 2, Lv)
            ac = ac.reshape(R_reps, 24, 2, Lv)
            ac_A = np.cumsum(ac[:, :12, :, :], axis=1)   # (R, 12, 2, Lv)
            ac_B = np.cumsum(ac[:, 12:, :, :], axis=1)   # (R, 12, 2, Lv)

            for n in NVALS:
                p_c = np.abs(ac_A[:, n - 1, :, :][:, :, k] / (float(n) * denom_base[None, None, :]))[:, :, ML].mean(axis=-1)
                y_c = np.abs(ac_B[:, n - 1, :, :][:, :, k] / (float(n) * denom_base[None, None, :]))[:, :, ML].mean(axis=-1)
                for r in range(R_reps):
                    P_null[r][ds][n][si] = p_c[r]
                    Y_null[r][ds][n][si] = y_c[r]
            cnt += 1
            if cnt % 150 == 0:
                print(f"  {ds}: {cnt}/{len(sub_order[ds])} ({time.time()-t0:.1f}s)", flush=True)
        print(f"  done {ds}: {cnt} ({time.time()-t0:.1f}s)", flush=True)

    # Evaluate external transfer on every realization r=0..R_reps-1
    rows = []
    for r in range(R_reps):
        for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
            for n in NVALS:
                def build_df(ds):
                    base = spec_lookup[(ds, n)].loc[sub_order[ds]].copy()
                    base["P_O1"] = P_null[r][ds][n][:, 0]
                    base["P_O2"] = P_null[r][ds][n][:, 1]
                    base["Y_O1"] = Y_null[r][ds][n][:, 0]
                    base["Y_O2"] = Y_null[r][ds][n][:, 1]
                    return base.reset_index()
                tr_df = build_df(tr_ds)
                te_df = build_df(te_ds)
                res = eval_external_pair(tr_df, te_df, n)
                rows.append(dict(rep=r, train=tr_ds, test=te_ds, n_epochs=n, duration_s=4*n, **res))

    df_null = pd.DataFrame(rows)
    # Summary by duration: average across both directions per rep, then mean & SD across reps
    per_rep_dur = df_null.groupby(["rep", "duration_s"])[
        ["G_P_to_M", "G_P_to_N", "G_P_to_E", "G_M", "G_N", "G_E", "Delta_M_N", "Delta_N_E", "Delta_M_E", "G_M_to_E"]
    ].mean().reset_index()

    sum_rows = []
    for dur, g in per_rep_dur.groupby("duration_s"):
        row = dict(scope=f"dur_{dur}s", duration_s=dur)
        for col in ["G_P_to_M", "G_P_to_N", "G_P_to_E", "G_M", "G_N", "G_E", "Delta_M_N", "Delta_N_E", "Delta_M_E", "G_M_to_E"]:
            row[f"{col}_mean"] = float(g[col].mean())
            row[f"{col}_sd"] = float(g[col].std(ddof=1))
        sum_rows.append(row)
    # Pooled across all 10 conditions per rep
    per_rep_all = df_null.groupby("rep")[
        ["G_P_to_M", "G_P_to_N", "G_P_to_E", "G_M", "G_N", "G_E", "Delta_M_N", "Delta_N_E", "Delta_M_E", "G_M_to_E"]
    ].mean()
    row_all = dict(scope="pooled_all", duration_s=-1)
    for col in per_rep_all.columns:
        row_all[f"{col}_mean"] = float(per_rep_all[col].mean())
        row_all[f"{col}_sd"] = float(per_rep_all[col].std(ddof=1))
    sum_rows.append(row_all)

    df_sum = pd.DataFrame(sum_rows)
    print("\n=== ZERO-PHASE-INFORMATION NULL SUMMARY (mean across R realizations, %) ===", flush=True)
    show_cols = ["scope", "G_P_to_E_mean", "G_M_mean", "G_M_sd", "G_N_mean", "G_E_mean", "Delta_M_E_mean", "Delta_M_E_sd", "G_M_to_E_mean"]
    ds_p = df_sum[show_cols].copy()
    for c in show_cols[1:]:
        ds_p[c] = (100.0 * ds_p[c]).round(3)
    print(ds_p.to_string(index=False), flush=True)

    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        df_null.to_csv(os.path.join(out_dir, "V31_ZERO_PHASE_NULL_RAW.csv"), index=False)
        df_sum.to_csv(os.path.join(out_dir, "V31_ZERO_PHASE_NULL_SUMMARY.csv"), index=False)
    return df_null, df_sum


def generate_gaussian_epoch_from_psd(W_psd, rng):
    """W_psd: (..., nf) real >=0 one-sided PSD (excluding DC/Nyquist scaling details -> symmetric Gaussian)."""
    shape = W_psd.shape
    zr = rng.standard_normal(shape)
    zi = rng.standard_normal(shape)
    spec = (zr + 1j * zi) * np.sqrt(np.maximum(W_psd, 0.0) / 2.0)
    spec[..., 0] = 0.0
    spec[..., -1] = np.real(spec[..., -1])
    return irfft(spec, n=T, axis=-1)


def run_part_b_parametric_regimes(N_subj=600):
    print(f"\n=== PART B: Pure Parametric Gaussian Generative Regimes (N_train={N_subj}, N_test={N_subj}, 48 s) ===", flush=True)
    h = morlet_kernel(FS, F0, omega0=OMEGA)
    H = np.fft.fft(h, n=T)
    freqs = np.fft.rfftfreq(T, d=1.0 / FS)
    nf = len(freqs)
    H2 = np.abs(H[:nf]) ** 2
    Lv = T - len(h) + 1
    k = np.rint(CYC * FS / F0).astype(int)
    k = k[k < Lv]
    ML = (CYC[:len(k)] >= 0.5) & (CYC[:len(k)] <= 5.0)
    nfft_conv = next_fast_len(T + len(h) - 1)
    H_conv = fft(h, n=nfft_conv)
    nfft_ac = next_fast_len(2 * Lv)
    denom_base = (Lv - k).astype(float)

    rng = np.random.default_rng(20263199)
    regimes = [
        "1_Stationary",
        "2_Power_Bandwidth_Bursting",
        "3_ConstPower_Bandwidth_Drift",
        "4_ConstPower_Freq_Drift",
    ]
    out_rows = []

    for regime in regimes:
        t0 = time.time()
        cohorts = {}
        for cname in ["train", "test"]:
            # Subject-level latent parameters (realistic resting-alpha diversity)
            f0_sub = rng.normal(10.0, 0.65, size=N_subj)             # individual alpha peak (Hz)
            bw_sub = np.exp(rng.normal(np.log(0.75), 0.45, size=N_subj))  # baseline Lorentzian HWHM (Hz)
            snr_sub = np.exp(rng.normal(np.log(6.0), 0.75, size=N_subj))  # baseline alpha-to-floor SNR
            burst_sub = rng.uniform(0.0, 1.35, size=N_subj)          # individual heterogeneity strength

            # Generate 24 epochs per subject (12 split A + 12 split B), 1 channel (or 2 independent -> let's do 1 clean channel)
            P_arr = np.empty(N_subj)
            Y_arr = np.empty(N_subj)
            AM_arr = np.empty(N_subj)
            AN_arr = np.empty(N_subj)
            AE_arr = np.empty(N_subj)
            Amag_arr = np.empty(N_subj)

            # Batch by chunks of 100 subjects for speed
            chunk = 100
            for s0 in range(0, N_subj, chunk):
                s1 = min(N_subj, s0 + chunk)
                m = s1 - s0
                # Epoch parameters: (m, 24)
                f_ep = np.broadcast_to(f0_sub[s0:s1, None], (m, 24)).copy()
                bw_ep = np.broadcast_to(bw_sub[s0:s1, None], (m, 24)).copy()
                amp_ep = np.ones((m, 24))
                snr_ep = np.broadcast_to(snr_sub[s0:s1, None], (m, 24)).copy()

                if regime == "1_Stationary":
                    pass
                elif regime == "2_Power_Bandwidth_Bursting":
                    # Bursty alpha: log-normal epoch amplitude bursts coupled with sharper/higher-SNR alpha peak
                    z = rng.standard_normal((m, 24))
                    b = burst_sub[s0:s1, None]
                    # Epoch alpha-peak power bursts while broadband floor stays ~1
                    alpha_scale = np.exp(b * z)
                    snr_ep = snr_ep * alpha_scale
                    bw_ep = bw_ep * np.exp(-0.25 * b * z)
                    amp_ep = np.ones((m, 24))  # floor=1, alpha peak scales by snr_ep -> E_e fluctuates strongly & couples with |rho_e|!
                elif regime == "3_ConstPower_Bandwidth_Drift":
                    # Constant total filtered power per epoch, but bandwidth fluctuates across epochs
                    z = rng.standard_normal((m, 24))
                    b = burst_sub[s0:s1, None]
                    bw_ep = np.clip(bw_ep * np.exp(0.75 * b * z), 0.12, 4.0)
                    snr_ep = snr_ep * np.exp(-0.6 * b * z)
                elif regime == "4_ConstPower_Freq_Drift":
                    # Constant power & bandwidth, but epoch peak frequency wanders around subject f0
                    z = rng.standard_normal((m, 24))
                    b = burst_sub[s0:s1, None]
                    f_ep = f_ep + (0.85 * b) * z

                # Construct Lorentzian + flat floor PSD: (m, 24, nf)
                df_grid = freqs[None, None, :] - f_ep[:, :, None]
                lor = (bw_ep[:, :, None] ** 2) / (df_grid ** 2 + bw_ep[:, :, None] ** 2)
                psd = amp_ep[:, :, None] * (1.0 + snr_ep[:, :, None] * lor)

                # For regimes 3 & 4, explicitly normalize each epoch's filtered power to EXACTLY 1.0
                # so Cov(E_e, rho_e) == 0 identically!
                if regime in ("3_ConstPower_Bandwidth_Drift", "4_ConstPower_Freq_Drift"):
                    filt_pow = (psd * H2[None, None, :]).sum(axis=-1, keepdims=True)
                    psd = psd / np.maximum(filt_pow, 1e-30)

                # Generate exact Gaussian time series (zero true phase dynamics!)
                x = generate_gaussian_epoch_from_psd(psd, rng)  # (m, 24, T)

                # Observed phase persistence P (split A = :12) and Y (split B = 12:)
                x_flat = x.reshape(m * 24, T)
                Xf = fft(x_flat, n=nfft_conv, axis=-1)
                W_sig = ifft(Xf * H_conv[None, :], axis=-1)[:, len(h) - 1:len(h) - 1 + Lv]
                mag = np.abs(W_sig)
                u = np.where(mag > 1e-15, W_sig / np.maximum(mag, 1e-15), 0.0)
                Fu = fft(u, n=nfft_ac, axis=-1)
                ac_u = ifft(Fu * np.conj(Fu), axis=-1)[:, :Lv].reshape(m, 24, Lv)
                P_curve = np.abs(ac_u[:, :12, :].sum(axis=1)[:, k] / (12.0 * denom_base[None, :]))
                Y_curve = np.abs(ac_u[:, 12:, :].sum(axis=1)[:, k] / (12.0 * denom_base[None, :]))
                P_arr[s0:s1] = P_curve[:, ML].mean(axis=1)
                Y_arr[s0:s1] = Y_curve[:, ML].mean(axis=1)

                # Analytic spectral estimators from split A empirical periodograms (exact same estimator as real EEG!)
                XA = rfft(x[:, :12, :], axis=-1)  # (m, 12, nf)
                W_emp = (np.abs(XA) ** 2) * H2[None, None, :]
                G = np.zeros((m, 12, T), dtype=complex)
                G[:, :, :nf] = W_emp
                ac_s = np.fft.ifft(G, axis=-1)
                E_pow = np.real(ac_s[:, :, 0])  # (m, 12)
                rho = ac_s[:, :, k] / E_pow[:, :, None]  # (m, 12, L)
                ab = np.abs(rho)
                F1_ep = gaussian_C1(ab)
                pdir = np.where(ab > 1e-15, rho / np.maximum(ab, 1e-15), 0.0)
                M_ep = pdir * F1_ep

                w_e = E_pow / np.sum(E_pow, axis=1, keepdims=True)
                rho_M = np.sum(w_e[:, :, None] * rho, axis=1)
                rho_N = np.mean(rho, axis=1)
                AM_arr[s0:s1] = gaussian_C1(np.abs(rho_M))[:, ML].mean(axis=1)
                AN_arr[s0:s1] = gaussian_C1(np.abs(rho_N))[:, ML].mean(axis=1)
                AE_arr[s0:s1] = np.abs(np.mean(M_ep, axis=1))[:, ML].mean(axis=1)
                Amag_arr[s0:s1] = np.mean(F1_ep, axis=1)[:, ML].mean(axis=1)

            cohorts[cname] = pd.DataFrame(dict(P=P_arr, Y=Y_arr, M=AM_arr, N=AN_arr, E=AE_arr, Mag=Amag_arr))

        # External transfer train -> test AND test -> train
        dir_res = []
        for tr_n, te_n in [("train", "test"), ("test", "train")]:
            tr, te = cohorts[tr_n], cohorts[te_n]
            Yte = te["Y"].to_numpy()
            R = {}
            for mname, feats in [("P", ["P"]), ("M", ["M"]), ("N", ["N"]), ("E", ["E"]), ("Mag", ["Mag"]),
                                 ("MP", ["M", "P"]), ("NP", ["N", "P"]), ("EP", ["E", "P"]), ("MagP", ["Mag", "P"])]:
                Xtr = np.column_stack([np.ones(len(tr))] + [tr[f].to_numpy() for f in feats])
                Xte = np.column_stack([np.ones(len(te))] + [te[f].to_numpy() for f in feats])
                coef = np.linalg.lstsq(Xtr, tr["Y"].to_numpy(), rcond=None)[0]
                R[mname] = float(np.mean((Yte - Xte @ coef) ** 2))
            g = lambda a, b: 1.0 - R[b] / R[a]
            dir_res.append(dict(
                G_P_to_E=g("P", "E"), G_P_to_M=g("P", "M"),
                G_M=g("M", "MP"), G_N=g("N", "NP"), G_E=g("E", "EP"), G_Mag=g("Mag", "MagP"),
                Delta_MN=g("M", "MP") - g("N", "NP"),
                Delta_NE=g("N", "NP") - g("E", "EP"),
                Delta_ME=g("M", "MP") - g("E", "EP"),
                G_M_to_N=g("M", "N"), G_N_to_E=g("N", "E"), G_Mag_to_E=g("Mag", "E"),
            ))
        avg = pd.DataFrame(dir_res).mean().to_dict()
        avg["regime"] = regime
        out_rows.append(avg)
        print(f"  {regime} ({time.time()-t0:.1f}s): P->E={100*avg['G_P_to_E']:.2f}%, G_M={100*avg['G_M']:.2f}%, "
              f"G_N={100*avg['G_N']:.2f}%, G_E={100*avg['G_E']:.2f}%, G_Mag={100*avg['G_Mag']:.2f}%, "
              f"Delta_ME={100*avg['Delta_ME']:.2f}pp", flush=True)

    df_reg = pd.DataFrame(out_rows)
    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        df_reg.to_csv(os.path.join(out_dir, "V31_PARAMETRIC_REGIMES.csv"), index=False)
    return df_reg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--nsubj", type=int, default=600)
    args = ap.parse_args()
    run_part_a_empirical_zero_phase(R_reps=args.reps)
    run_part_b_parametric_regimes(N_subj=args.nsubj)
