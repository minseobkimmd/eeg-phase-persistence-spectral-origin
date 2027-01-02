# -*- coding: utf-8 -*-
"""v37 Equal-Temporal-Support Controls (Valid vs Circular vs Valid-Matched Filtered Autocorr),
Complete 5x5 (n_A x n_B) Predictor/Target Duration Grid, and K=1,000 Surrogate Bias Separation.

Addresses Reviewer Major Comments 1, 3, and 6 on the strict overlap-free cohort (TDBRAIN n=570, Dortmund n=606).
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
from pacf_core_v7 import FS, CYCLES_COMMON, morlet_kernel, gaussian_C1

T = 2000
F0 = 10.0
OMEGA = 7.5
CYC = CYCLES_COMMON
NVALS = [1, 2, 4, 8, 12]


def phi_complex(rho):
    ab = np.abs(rho)
    F = gaussian_C1(ab)
    return np.where(ab > 1e-15, (rho / np.maximum(ab, 1e-15)) * F, 0.0)


def eval_external_boot(data_cond, B=2000, seed=20263700):
    """Evaluate external transfer across all 5 durations (and 10-cond pooled) with joint both-cohort bootstrap."""
    rng = np.random.default_rng(seed)
    n_td = data_cond["tdbrain"][12]["Y"].shape[0]
    n_do = data_cond["dortmund"][12]["Y"].shape[0]
    models = [("P", ["P"]), ("M", ["M"]), ("N", ["N"]), ("E", ["E"]),
              ("MP", ["M", "P"]), ("NP", ["N", "P"]), ("EP", ["E", "P"])]
    keys = ["G_P_to_M", "G_P_to_N", "G_P_to_E", "G_M", "G_N", "G_E", "Delta_M_N", "Delta_M_E", "G_M_to_E"]

    def run_pair(tr_ds, te_ds, n, itr, ite):
        tr, te = data_cond[tr_ds][n], data_cond[te_ds][n]
        ntr, nte = len(itr), len(ite)
        one_tr, one_te = np.ones(ntr), np.ones(nte)
        Yte = te["Y"][ite]
        R = {}
        for mname, feats in models:
            pr = np.empty((nte, 2))
            for j in range(2):
                ytr = tr["Y"][itr, j]
                Xtr = np.column_stack([one_tr] + [tr[f][itr, j] for f in feats])
                Xte = np.column_stack([one_te] + [te[f][ite, j] for f in feats])
                coef = np.linalg.solve(Xtr.T @ Xtr + 1e-12 * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
                pr[:, j] = Xte @ coef
            R[mname] = float(np.mean((Yte - pr) ** 2))
        g = lambda a, b: 1.0 - R[b] / R[a]
        G_M, G_N, G_E = g("M", "MP"), g("N", "NP"), g("E", "EP")
        return np.array([g("P", "M"), g("P", "N"), g("P", "E"), G_M, G_N, G_E, G_M - G_N, G_M - G_E, g("M", "E")])

    idx_full = {"tdbrain": np.arange(n_td), "dortmund": np.arange(n_do)}
    pt_dur = {}
    for n in NVALS:
        v1 = run_pair("tdbrain", "dortmund", n, idx_full["tdbrain"], idx_full["dortmund"])
        v2 = run_pair("dortmund", "tdbrain", n, idx_full["dortmund"], idx_full["tdbrain"])
        pt_dur[n] = 0.5 * (v1 + v2)
    pt_all = np.mean([pt_dur[n] for n in NVALS], axis=0)

    b_dur = {n: np.empty((B, len(keys))) for n in NVALS}
    b_all = np.empty((B, len(keys)))
    for b in range(B):
        im = {"tdbrain": rng.integers(0, n_td, n_td), "dortmund": rng.integers(0, n_do, n_do)}
        acc = []
        for n in NVALS:
            v1 = run_pair("tdbrain", "dortmund", n, im["tdbrain"], im["dortmund"])
            v2 = run_pair("dortmund", "tdbrain", n, im["dortmund"], im["tdbrain"])
            vn = 0.5 * (v1 + v2)
            b_dur[n][b] = vn
            acc.append(vn)
        b_all[b] = np.mean(acc, axis=0)

    rows = []
    for n in NVALS:
        for j, k in enumerate(keys):
            rows.append(dict(scope=f"dur_{4*n}s", duration_s=4*n, metric=k,
                             point=float(pt_dur[n][j]),
                             ci_lo=float(np.percentile(b_dur[n][:, j], 2.5)),
                             ci_hi=float(np.percentile(b_dur[n][:, j], 97.5))))
    for j, k in enumerate(keys):
        rows.append(dict(scope="pooled_all", duration_s=-1, metric=k,
                         point=float(pt_all[j]),
                         ci_lo=float(np.percentile(b_all[:, j], 2.5)),
                         ci_hi=float(np.percentile(b_all[:, j], 97.5))))
    return rows


def run_part_a_temporal_support(subjects_data, B=2000):
    print("\n=== PART A: Equal-Temporal-Support Controls (Valid vs Circular vs Valid-Matched) ===", flush=True)
    h = morlet_kernel(FS, F0, omega0=OMEGA)
    Lv = T - len(h) + 1  # 805 samples
    k = np.rint(CYC * FS / F0).astype(int)
    k = k[k < Lv]
    ML = (CYC[:len(k)] >= 0.5) & (CYC[:len(k)] <= 5.0)
    k_ml = k[ML]  # 46 lags
    denom_valid = (Lv - k_ml).astype(float)

    nfft_conv = next_fast_len(T + len(h) - 1)
    H_conv = fft(h, n=nfft_conv)
    nfft_ac_v = next_fast_len(2 * Lv)

    H_T = np.fft.fft(h, n=T)
    nf = T // 2 + 1
    H2 = np.abs(H_T[:nf]) ** 2

    # 3 conditions storage
    cond_names = ["1_Original_Valid_vs_FFT", "2_Circular_vs_FFT", "3_Valid_vs_ValidFilteredAutocorr"]
    store = {cn: {ds: {n: None for n in NVALS} for ds in ["tdbrain", "dortmund"]} for cn in cond_names}

    t0 = time.time()
    for ds in ["tdbrain", "dortmund"]:
        subs = sorted(subjects_data[ds].keys())
        N_sub = len(subs)
        for cn in cond_names:
            for n in NVALS:
                store[cn][ds][n] = {c: np.empty((N_sub, 2)) for c in ["P", "Y", "M", "N", "E"]}

        for si, sub in enumerate(subs):
            A, B_rev = subjects_data[ds][sub]  # (12, 2, T)
            AB = np.concatenate([A, B_rev], axis=0)  # (24, 2, T)

            # --- 1. Valid linear convolution (exact same as primary) ---
            Xf = fft(AB, n=nfft_conv, axis=-1)
            Z_val = ifft(Xf * H_conv[None, None, :], axis=-1)[:, :, len(h) - 1:len(h) - 1 + Lv]  # (24, 2, Lv)
            mag_v = np.abs(Z_val)
            u_val = np.where(mag_v > 1e-15, Z_val / np.maximum(mag_v, 1e-15), 0.0)
            Fu_v = fft(u_val, n=nfft_ac_v, axis=-1)
            ac_uv = ifft(Fu_v * np.conj(Fu_v), axis=-1)[:, :, k_ml]  # (24, 2, 46)
            ac_uv_A = np.cumsum(ac_uv[:12], axis=0)
            ac_uv_B = np.cumsum(ac_uv[12:], axis=0)

            # --- 2. Circular convolution (exact 4-s circular support matching FFT periodogram) ---
            # Note: zero-phase-centered circular convolution uses fft(AB, T) * H_T
            X_circ = fft(AB, n=T, axis=-1)
            Z_circ = ifft(X_circ * H_T[None, None, :], axis=-1)  # (24, 2, T)
            mag_c = np.abs(Z_circ)
            u_circ = np.where(mag_c > 1e-15, Z_circ / np.maximum(mag_c, 1e-15), 0.0)
            Fu_c = fft(u_circ, n=T, axis=-1)
            ac_uc = ifft(Fu_c * np.conj(Fu_c), axis=-1)[:, :, k_ml]  # (24, 2, 46), denom = T
            ac_uc_A = np.cumsum(ac_uc[:12], axis=0)
            ac_uc_B = np.cumsum(ac_uc[12:], axis=0)

            # --- 3. Full-epoch FFT spectral estimators (used by Cond 1 and Cond 2) ---
            XA = rfft(A, axis=-1)
            W_spec = (np.abs(XA) ** 2) * H2[None, None, :]
            G = np.zeros((12, 2, T), dtype=complex)
            G[:, :, :nf] = W_spec
            ac_s = np.fft.ifft(G, axis=-1)
            E_fft = np.real(ac_s[:, :, 0])
            rho_fft = ac_s[:, :, k_ml] / np.maximum(E_fft[:, :, None], 1e-30)
            Phi_fft = phi_complex(rho_fft)

            # --- 4. Valid-region filtered complex autocorrelation (EXACT same valid pairs as P_valid!) ---
            ZA = Z_val[:12]  # (12, 2, Lv)
            # Cross-product sum_t z(t+k) z*(t) via zero-padded FFT
            Fz_v = fft(ZA, n=nfft_ac_v, axis=-1)
            ac_zv = ifft(Fz_v * np.conj(Fz_v), axis=-1)[:, :, k_ml]  # (12, 2, 46)
            # Exact lagged energy denominators: sum_{t=0}^{Lv-1-k} |z(t+k)|^2 and sum_{t=0}^{Lv-1-k} |z(t)|^2
            pow_z = (ZA.real ** 2 + ZA.imag ** 2)  # (12, 2, Lv)
            cs_pow = np.cumsum(pow_z, axis=-1)     # (12, 2, Lv)
            tot_pow = cs_pow[:, :, -1:]            # (12, 2, 1)
            # sum_{t=0}^{Lv-1-k} |z(t)|^2 = cs_pow[:, :, Lv-1-k]
            e_left = cs_pow[:, :, Lv - 1 - k_ml]   # (12, 2, 46)
            # sum_{t=0}^{Lv-1-k} |z(t+k)|^2 = tot_pow - cs_pow[:, :, k-1] (for k>0)
            e_right = tot_pow - cs_pow[:, :, k_ml - 1]  # (12, 2, 46), all k_ml >= 25 > 0
            denom_zv_ep = np.sqrt(np.maximum(e_left * e_right, 1e-30))
            rho_val_ep = ac_zv / denom_zv_ep       # (12, 2, 46) per-epoch valid complex autocorrelation!
            Phi_val_ep = phi_complex(rho_val_ep)

            for n in NVALS:
                # Valid P and Y
                Pv = np.abs(ac_uv_A[n - 1] / (float(n) * denom_valid[None, :])).mean(axis=-1)
                Yv = np.abs(ac_uv_B[n - 1] / (float(n) * denom_valid[None, :])).mean(axis=-1)
                # Circular P and Y
                Pc = np.abs(ac_uc_A[n - 1] / (float(n) * float(T))).mean(axis=-1)
                Yc = np.abs(ac_uc_B[n - 1] / (float(n) * float(T))).mean(axis=-1)

                # FFT M, N, E
                w_e = E_fft[:n] / np.sum(E_fft[:n], axis=0, keepdims=True)
                AM_fft = gaussian_C1(np.abs(np.sum(w_e[:, :, None] * rho_fft[:n], axis=0))).mean(axis=-1)
                AN_fft = gaussian_C1(np.abs(np.mean(rho_fft[:n], axis=0))).mean(axis=-1)
                AE_fft = np.abs(np.mean(Phi_fft[:n], axis=0)).mean(axis=-1)

                # Valid-region M (power-pooled cross-products), N (equal-weight rho_val), E (equal-weight Phi(rho_val))
                rho_val_M = np.sum(ac_zv[:n], axis=0) / np.sqrt(np.maximum(np.sum(e_left[:n], axis=0) * np.sum(e_right[:n], axis=0), 1e-30))
                rho_val_N = np.mean(rho_val_ep[:n], axis=0)
                AM_val = gaussian_C1(np.abs(rho_val_M)).mean(axis=-1)
                AN_val = gaussian_C1(np.abs(rho_val_N)).mean(axis=-1)
                AE_val = np.abs(np.mean(Phi_val_ep[:n], axis=0)).mean(axis=-1)

                for cname, P_, Y_, M_, N_, E_ in [
                    ("1_Original_Valid_vs_FFT", Pv, Yv, AM_fft, AN_fft, AE_fft),
                    ("2_Circular_vs_FFT", Pc, Yc, AM_fft, AN_fft, AE_fft),
                    ("3_Valid_vs_ValidFilteredAutocorr", Pv, Yv, AM_val, AN_val, AE_val),
                ]:
                    store[cname][ds][n]["P"][si] = P_
                    store[cname][ds][n]["Y"][si] = Y_
                    store[cname][ds][n]["M"][si] = M_
                    store[cname][ds][n]["N"][si] = N_
                    store[cname][ds][n]["E"][si] = E_
        print(f"  computed {ds} ({time.time()-t0:.1f}s)", flush=True)

    all_rows = []
    for ci, cn in enumerate(cond_names):
        rlist = eval_external_boot(store[cn], B=B, seed=20263700 + ci)
        for r in rlist:
            r["condition"] = cn
            all_rows.append(r)

    df = pd.DataFrame(all_rows)
    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        df.to_csv(os.path.join(out_dir, "V37_TEMPORAL_SUPPORT_CONTROLS.csv"), index=False)

    print("\n=== EQUAL-TEMPORAL-SUPPORT RESULTS (pooled_all & dur_48s, %) ===", flush=True)
    for sc in ["pooled_all", "dur_48s"]:
        print(f"\n--- {sc} ---", flush=True)
        sub = df[(df.scope == sc) & (df.metric.isin(["G_P_to_E", "G_P_to_N", "G_M", "G_N", "G_E", "Delta_M_E", "G_M_to_E"]))].copy()
        sub["str"] = sub.apply(lambda r: f"{100*r.point:+.2f} [{100*r.ci_lo:+.2f},{100*r.ci_hi:+.2f}]", axis=1)
        piv = sub.pivot(index="condition", columns="metric", values="str")[["G_P_to_E", "G_P_to_N", "G_M", "G_N", "G_E", "Delta_M_E", "G_M_to_E"]]
        print(piv.to_string(), flush=True)


def run_part_b_5x5_grid():
    print("\n=== PART B: Complete 5x5 (n_A x n_B) Predictor x Target Duration Grid ===", flush=True)
    raw = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    raw = raw[raw.valid_24].copy()

    # Extract per-(ds, n, ch) arrays aligned by sorted subject
    arr = {}
    for ds in ["tdbrain", "dortmund"]:
        subs = sorted(raw[raw.dataset == ds]["subject"].unique())
        for n in NVALS:
            g = raw[(raw.dataset == ds) & (raw.n_epochs == n)]
            rec = {}
            for ch in ["O1", "O2"]:
                h_df = g[g.channel == ch].set_index("subject").loc[subs]
                rec[ch] = {c: h_df[c].to_numpy() for c in ["P_n", "Y_n", "A_psdpool", "A_N", "A_complex"]}
            arr[(ds, n)] = rec

    rows = []
    for nA in NVALS:
        for nB in NVALS:
            dir_vals = []
            for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
                trA, trB = arr[(tr_ds, nA)], arr[(tr_ds, nB)]
                teA, teB = arr[(te_ds, nA)], arr[(te_ds, nB)]
                ntr, nte = len(trA["O1"]["P_n"]), len(teA["O1"]["P_n"])
                Yte = np.column_stack([teB["O1"]["Y_n"], teB["O2"]["Y_n"]])
                R = {}
                for mname, feats in [("P", ["P_n"]), ("M", ["A_psdpool"]), ("N", ["A_N"]), ("E", ["A_complex"]),
                                     ("MP", ["A_psdpool", "P_n"]), ("NP", ["A_N", "P_n"]), ("EP", ["A_complex", "P_n"])]:
                    pr = np.empty((nte, 2))
                    for j, ch in enumerate(["O1", "O2"]):
                        ytr = trB[ch]["Y_n"]
                        Xtr = np.column_stack([np.ones(ntr)] + [trA[ch][f] for f in feats])
                        Xte = np.column_stack([np.ones(nte)] + [teA[ch][f] for f in feats])
                        coef = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
                        pr[:, j] = Xte @ coef
                    R[mname] = float(np.mean((Yte - pr) ** 2))
                g = lambda a, b: 1.0 - R[b] / R[a]
                dir_vals.append((g("P", "E"), g("M", "MP"), g("N", "NP"), g("E", "EP"), g("M", "MP") - g("E", "EP"), g("M", "E")))
            mvals = np.mean(dir_vals, axis=0)
            rows.append(dict(
                n_A=nA, dur_A=4*nA, n_B=nB, dur_B=4*nB,
                G_P_to_E=mvals[0], G_M=mvals[1], G_N=mvals[2], G_E=mvals[3],
                Delta_G=mvals[4], G_M_to_E=mvals[5]
            ))
    df5 = pd.DataFrame(rows)
    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        df5.to_csv(os.path.join(out_dir, "V37_5X5_DURATION_GRID.csv"), index=False)

    for metric in ["G_P_to_E", "G_M", "G_E", "Delta_G"]:
        piv = (100.0 * df5.pivot(index="dur_A", columns="dur_B", values=metric)).round(2)
        print(f"\n5x5 Grid {metric} (rows=dur_A, cols=dur_B, %):", flush=True)
        print(piv.to_string(), flush=True)


def run_part_c_high_K_surrogate_bias(subjects_data, K=1000, n_per_ds=20):
    print(f"\n=== PART C: K={K} Surrogate Separation (A_E vs |E[C_hat]| vs E[|C_hat|], {2*n_per_ds} subjects) ===", flush=True)
    h = morlet_kernel(FS, F0, omega0=OMEGA)
    Lv = T - len(h) + 1
    k = np.rint(CYC * FS / F0).astype(int)
    k = k[k < Lv]
    ML = (CYC[:len(k)] >= 0.5) & (CYC[:len(k)] <= 5.0)
    k_ml = k[ML]
    denom_v = (Lv - k_ml).astype(float)

    nfft_conv = next_fast_len(T + len(h) - 1)
    H_conv = fft(h, n=nfft_conv)
    nfft_ac = next_fast_len(2 * Lv)
    H_T = np.fft.fft(h, n=T)
    nf = T // 2 + 1
    H2 = np.abs(H_T[:nf]) ** 2

    rng = np.random.default_rng(20263799)
    rows = []
    t0 = time.time()

    for ds in ["tdbrain", "dortmund"]:
        subs = sorted(subjects_data[ds].keys())
        sel_idx = np.linspace(0, len(subs) - 1, n_per_ds, dtype=int)
        for idx in sel_idx:
            sub = subs[idx]
            A, _ = subjects_data[ds][sub]  # (12, 2, T), use O1 (ch=0)
            a0 = A[:, 0, :]  # (12, T)

            # Analytic A_E at n=1 (4s) and n=12 (48s)
            XA = rfft(a0, axis=-1)  # (12, nf)
            W_spec = (np.abs(XA) ** 2) * H2[None, :]
            G = np.zeros((12, T), dtype=complex)
            G[:, :nf] = W_spec
            ac_s = np.fft.ifft(G, axis=-1)
            rho = ac_s[:, k_ml] / np.maximum(np.real(ac_s[:, 0:1]), 1e-30)
            Phi_ep = phi_complex(rho)
            AE_4 = float(np.abs(Phi_ep[0]).mean())
            AE_48 = float(np.abs(Phi_ep.mean(axis=0)).mean())

            # Generate K=1,000 surrogates in chunks of 100 to keep memory small
            c_complex_4 = np.zeros((K, len(k_ml)), dtype=complex)
            c_complex_48 = np.zeros((K, len(k_ml)), dtype=complex)
            chunk = 100
            for c0 in range(0, K, chunk):
                c1 = min(K, c0 + chunk)
                m = c1 - c0
                phi = rng.uniform(0, 2 * np.pi, size=(m, 12, nf))
                rot = np.exp(1j * phi)
                rot[:, :, 0] = 1.0
                rot[:, :, -1] = 1.0
                xr = irfft(XA[None, :, :] * rot, n=T, axis=-1).reshape(m * 12, T)
                Xf = fft(xr, n=nfft_conv, axis=-1)
                W = ifft(Xf * H_conv[None, :], axis=-1)[:, len(h) - 1:len(h) - 1 + Lv]
                mag = np.abs(W)
                u = np.where(mag > 1e-15, W / np.maximum(mag, 1e-15), 0.0)
                Fu = fft(u, n=nfft_ac, axis=-1)
                ac = ifft(Fu * np.conj(Fu), axis=-1)[:, k_ml].reshape(m, 12, len(k_ml))
                c_complex_4[c0:c1] = ac[:, 0, :] / denom_v[None, :]
                c_complex_48[c0:c1] = ac.sum(axis=1) / (12.0 * denom_v[None, :])

            for dur, AE_v, c_arr in [(4, AE_4, c_complex_4), (48, AE_48, c_complex_48)]:
                abs_mean_c = float(np.abs(c_arr.mean(axis=0)).mean())   # |E_theta[C_hat]|
                mean_abs_c = float(np.abs(c_arr).mean(axis=0).mean())   # E_theta[|C_hat|]
                rows.append(dict(
                    dataset=ds, subject=sub, duration_s=dur, K=K,
                    A_E=AE_v, abs_E_C=abs_mean_c, E_abs_C=mean_abs_c,
                    gauss_gap=AE_v - abs_mean_c,
                    mag_bias=mean_abs_c - abs_mean_c,
                    total_gap=AE_v - mean_abs_c,
                ))
        print(f"  done K={K} for {ds} ({time.time()-t0:.1f}s)", flush=True)

    df_k = pd.DataFrame(rows)
    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        df_k.to_csv(os.path.join(out_dir, "V37_HIGH_K_SURROGATE_SEPARATION.csv"), index=False)

    for dur, g in df_k.groupby("duration_s"):
        r_am = np.corrcoef(g["A_E"], g["abs_E_C"])[0, 1]
        r_ma = np.corrcoef(g["A_E"], g["E_abs_C"])[0, 1]
        print(f"  {dur:2d} s (n={len(g)}): mean A_E={g.A_E.mean():.4f}, |E[C]|={g.abs_E_C.mean():.4f}, E[|C|]={g.E_abs_C.mean():.4f} | "
              f"gauss_gap={g.gauss_gap.mean():+.4f}, mag_bias={g.mag_bias.mean():+.4f} | "
              f"r(A_E,|E[C]|)={r_am:.5f}, r(A_E,E[|C|])={r_ma:.5f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--K", type=int, default=1000)
    args = ap.parse_args()

    raw = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    valid_subs = {ds: set(raw[(raw.dataset == ds) & (raw.valid_24)]["subject"].astype(str).unique())
                  for ds in ["tdbrain", "dortmund"]}
    subjects_data = {ds: {} for ds in ["tdbrain", "dortmund"]}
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
            subjects_data[ds][sub] = (d[:12].copy(), d[-12:][::-1].copy())

    run_part_b_5x5_grid()
    run_part_a_temporal_support(subjects_data, B=args.B)
    run_part_c_high_K_surrogate_bias(subjects_data, K=args.K, n_per_ds=20)
    print("\nSaved all V37 canonical CSVs.", flush=True)


if __name__ == "__main__":
    main()
