# -*- coding: utf-8 -*-
"""v64 Lag-Resolved Operator Sensitivity: Why 90%-CDF Lifetime Attenuates While 16-Cycle AUC Preserves Aggregation Bias (v22).

Computes full 0.5-16.0-cycle (156 lags) curves P(k), A_M(k), A_N(k), A_E(k) on the
1,176 overlap-free participants (O1/O2, 48 s, Morlet f0=10 Hz, omega0=7.5), and decomposes:
  1. Lag-resolved spectral inflation A_M(k) - A_E(k) and normalized-shape discrepancy
     tilde{A}_M(k) - tilde{A}_E(k) where tilde{C}(k) = C(k) / sum_{k'} C(k').
  2. First-order quantile sensitivity formula:
         delta L = [0.9 * sum_{k=1}^K delta C(k) - sum_{k=1}^L delta C(k)] / C(L)
     showing why scale-like inflation largely cancels in normalized cumulative quantiles
     (while remaining full-strength in curve AUC) and how tiny C(L) at long lags amplifies tail noise.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.fft import rfft, fft, ifft, next_fast_len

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
from pacf_core_v7 import FS, morlet_kernel, gaussian_C1

T = 2000
F0 = 10.0
OMEGA = 7.5
N_EP = 12


def main():
    t0 = time.time()
    raw = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    raw = raw[raw.valid_24].copy()
    valid_subs = {ds: sorted(raw[raw.dataset == ds]["subject"].astype(str).unique()) for ds in ["tdbrain", "dortmund"]}

    h = morlet_kernel(FS, F0, omega0=OMEGA)
    Lh = len(h)
    Lv = T - Lh + 1
    nf = T // 2 + 1
    H2 = np.abs(np.fft.fft(h, n=T)[:nf]) ** 2

    cyc = np.round(np.arange(0.5, 16.01, 0.1), 1)  # 156 lags: 0.5 .. 16.0 cycles
    k_lags = np.rint(cyc * FS / F0).astype(int)
    denom = (Lv - k_lags).astype(np.float64)
    nfft_conv = next_fast_len(T + Lh - 1)
    H_conv = fft(h, n=nfft_conv)
    nfft_ac = next_fast_len(2 * Lv)

    curves = {}
    for ds in ["tdbrain", "dortmund"]:
        subs = valid_subs[ds]
        cdir = os.path.join(RES_PROJ, f"cache_{ds}")
        smap = {}
        for fn in sorted(os.listdir(cdir)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(os.path.join(cdir, fn), allow_pickle=True)
            s = str(z["subject"])
            if s in set(subs):
                smap[s] = z["data"].astype(np.float64)

        N = len(subs)
        L = len(k_lags)
        AM = np.empty((N, 2, L))
        AN = np.empty((N, 2, L))
        AE = np.empty((N, 2, L))
        PA = np.empty((N, 2, L))
        PB = np.empty((N, 2, L))
        for si, s in enumerate(subs):
            d = smap[s]
            A = d[:N_EP]
            B = d[-N_EP:]
            X = rfft(A, axis=-1)
            W = (np.abs(X) ** 2) * H2[None, None, :]
            G = np.zeros((N_EP, 2, T), dtype=np.complex128)
            G[:, :, :nf] = W
            ac = np.fft.ifft(G, axis=-1)
            E = np.maximum(np.real(ac[:, :, 0]), 1e-30)
            rho = ac[:, :, k_lags] / E[:, :, None]
            ab = np.abs(rho)
            F1 = gaussian_C1(ab)
            Phi = np.where(ab > 1e-15, rho / np.maximum(ab, 1e-15), 0.0) * F1
            w = E / E.sum(axis=0, keepdims=True)
            AM[si] = gaussian_C1(np.abs(np.sum(w[:, :, None] * rho, axis=0)))
            AN[si] = gaussian_C1(np.abs(np.mean(rho, axis=0)))
            AE[si] = np.abs(np.mean(Phi, axis=0))

            AB = np.concatenate([A, B], axis=0)
            Wsig = ifft(fft(AB, n=nfft_conv, axis=-1) * H_conv[None, None, :], axis=-1)[:, :, Lh - 1:Lh - 1 + Lv]
            mag = np.abs(Wsig)
            u = np.where(mag > 1e-15, Wsig / np.maximum(mag, 1e-15), 0.0)
            Fu = fft(u, n=nfft_ac, axis=-1)
            ac_u = ifft(Fu * np.conj(Fu), axis=-1)[:, :, k_lags]
            PA[si] = np.abs(ac_u[:N_EP].sum(axis=0) / (N_EP * denom[None, :]))
            PB[si] = np.abs(ac_u[N_EP:].sum(axis=0) / (N_EP * denom[None, :]))
        curves[ds] = dict(AM=AM, AN=AN, AE=AE, PA=PA, PB=PB)

    # Combine all 1,176 x 2 = 2,352 subject-channel curves for lag-profile analysis
    AM_all = np.concatenate([curves["tdbrain"]["AM"], curves["dortmund"]["AM"]], axis=0).reshape(-1, len(cyc))
    AN_all = np.concatenate([curves["tdbrain"]["AN"], curves["dortmund"]["AN"]], axis=0).reshape(-1, len(cyc))
    AE_all = np.concatenate([curves["tdbrain"]["AE"], curves["dortmund"]["AE"]], axis=0).reshape(-1, len(cyc))
    PA_all = np.concatenate([curves["tdbrain"]["PA"], curves["dortmund"]["PA"]], axis=0).reshape(-1, len(cyc))

    # Normalized curve shapes tilde{C}(k) = C(k) / sum C(k) over 0.5-16 cycles
    AM_norm = AM_all / AM_all.sum(axis=1, keepdims=True)
    AE_norm = AE_all / AE_all.sum(axis=1, keepdims=True)

    # Lag-resolved profile CSV
    lag_df = pd.DataFrame({
        "lag_cycles": cyc,
        "mean_PA": PA_all.mean(axis=0),
        "mean_AM": AM_all.mean(axis=0),
        "mean_AN": AN_all.mean(axis=0),
        "mean_AE": AE_all.mean(axis=0),
        "mean_diff_AM_AE": (AM_all - AE_all).mean(axis=0),
        "rel_diff_pct": 100.0 * (AM_all - AE_all).mean(axis=0) / AE_all.mean(axis=0),
        "mean_norm_diff_AM_AE": (AM_norm - AE_norm).mean(axis=0),
    })
    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        lag_df.to_csv(os.path.join(out_d, "V64_LAG_PROFILE_CURVES.csv"), index=False)

    # Quantify proportional-shift vs shape-shift cancellation across 0.5-8, 0.5-12, 0.5-16 cycles
    mech_rows = []
    for kmax in [8.0, 12.0, 16.0]:
        m = cyc <= kmax + 1e-6
        c_sub = cyc[m]
        dc = 0.1
        am = AM_all[:, m]
        ae = AE_all[:, m]
        pa = PA_all[:, m]

        # Total mass (AUC) relative shift
        auc_m = am.sum(axis=1) * dc
        auc_e = ae.sum(axis=1) * dc
        rel_auc_shift = 100.0 * (auc_m - auc_e) / auc_e  # %

        # L1 shape difference after area normalization vs before area normalization
        raw_l1 = np.sum(np.abs(am - ae), axis=1) / np.sum(ae, axis=1)
        shape_l1 = np.sum(np.abs(am / am.sum(axis=1, keepdims=True) - ae / ae.sum(axis=1, keepdims=True)), axis=1)
        # Fraction of raw L1 discrepancy removed by area normalization!
        prop_cancel_frac = 100.0 * (1.0 - shape_l1 / np.maximum(raw_l1, 1e-12))

        # Full-sum 90%-CDF lifetime (continuous linear interpolation for exact sensitivity check)
        def cdf90_interp(mat):
            cs = np.cumsum(mat, axis=1)
            cdf = cs / cs[:, -1:]
            idx = np.argmax(cdf >= 0.9, axis=1)
            out = np.empty(len(mat))
            c_at_L = np.empty(len(mat))
            for i in range(len(mat)):
                j = idx[i]
                if j == 0:
                    out[i] = c_sub[0]
                    c_at_L[i] = mat[i, 0]
                else:
                    frac = (0.9 - cdf[i, j - 1]) / max(cdf[i, j] - cdf[i, j - 1], 1e-12)
                    out[i] = c_sub[j - 1] + frac * dc
                    c_at_L[i] = (1.0 - frac) * mat[i, j - 1] + frac * mat[i, j]
            return out, idx, c_at_L

        L_e, idx_e, C_at_Le = cdf90_interp(ae)
        L_m, _, _ = cdf90_interp(am)
        dL_obs = L_m - L_e
        rel_L_shift = 100.0 * dL_obs / L_e

        # First-order sensitivity prediction: delta L = [0.9 * sum(dC) - sum_{<=L}(dC)] / C(L) * dc
        dC = am - ae
        dL_lin = np.empty(len(am))
        num_total = 0.9 * np.sum(dC, axis=1)
        num_part = np.array([np.sum(dC[i, :idx_e[i] + 1]) for i in range(len(am))])
        dL_lin = (num_total - num_part) / np.maximum(C_at_Le, 1e-12) * dc
        r_lin = float(np.corrcoef(dL_obs, dL_lin)[0, 1])

        # Cancellation ratio of numerator: |0.9*sum(dC) - sum_{<=L}(dC)| / |0.9*sum(dC)|
        num_cancel = 100.0 * (1.0 - np.median(np.abs(num_total - num_part) / np.maximum(np.abs(num_total), 1e-12)))

        # Cross-subject correlation between M and E for AUC vs full-sum 90%-CDF lifetime
        r_auc_me = float(np.corrcoef(auc_m, auc_e)[0, 1])
        r_L_me = float(np.corrcoef(L_m, L_e)[0, 1])

        # Also compute 16-cycle / 8-cycle / 12-cycle tail C(L) on observed PA (noise-floor ratio!)
        L_pa, _, C_at_Lpa = cdf90_interp(pa)

        mech_rows.append(dict(
            lag_range=f"0.5-{int(kmax)} cyc",
            mean_rel_auc_shift_pct=float(rel_auc_shift.mean()),
            median_rel_L_shift_pct=float(np.median(rel_L_shift)),
            mean_rel_L_shift_pct=float(rel_L_shift.mean()),
            raw_L1_pct=100.0 * float(raw_l1.mean()),
            norm_shape_L1_pct=100.0 * float(shape_l1.mean()),
            median_prop_cancel_pct=float(np.median(prop_cancel_frac)),
            median_numer_cancel_pct=float(num_cancel),
            first_order_r=r_lin,
            mean_C_at_L_AE=float(C_at_Le.mean()),
            mean_C_at_L_PA=float(C_at_Lpa.mean()),
            r_AM_AE_AUC=r_auc_me,
            r_AM_AE_L90=r_L_me,
        ))

    df_m = pd.DataFrame(mech_rows)
    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_m.to_csv(os.path.join(out_d, "V64_LIFETIME_VS_AUC_MECHANISM.csv"), index=False)

    print("\n=== LAG-RESOLVED LIFETIME vs. AUC OPERATOR SENSITIVITY (N = 1,176 x 2 ch = 2,352 curves) ===")
    print(df_m.to_string(index=False))
    print("\nLag profile of A_M - A_E (selected lags):")
    for lg in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 12.0, 16.0]:
        r = lag_df[np.isclose(lag_df.lag_cycles, lg)].iloc[0]
        print(f"  {lg:4.1f} cyc: PA={r['mean_PA']:.4f}, AM={r['mean_AM']:.4f}, AE={r['mean_AE']:.4f}, "
              f"AM-AE={r['mean_diff_AM_AE']:+.4f} ({r['rel_diff_pct']:+.1f}%)")
    print(f"\nDONE in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
