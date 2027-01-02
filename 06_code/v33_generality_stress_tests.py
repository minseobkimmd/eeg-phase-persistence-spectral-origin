# -*- coding: utf-8 -*-
"""v33 Generality & Robustness Stress Tests (common24: TDBRAIN 570, Dortmund 606).

Tests BOTH core propositions:
  (I)  Epoch-wise analytic spectrum predicts phase persistence better than direct phase (G_{P->A} > 0, G_A ~ 0)
  (II) Premature mean-PSD averaging creates apparent phase-specific gain that vanishes under epoch-wise spectra (Delta_G > 0)

Across 8 methodological variations (at 16 s and 48 s, both transfer directions, 2,000 joint both-cohort bootstrap):
  1. Primary_10Hz_w7.5_coh    : fixed 10 Hz, omega0=7.5, coherent C1 (baseline check)
  2. Incoherent_Target_C1     : incoherent epoch-averaged C1 target (Y_incoh = mean_e |C1_e|), matched A_mag
  3. Kernel_Broad_w5.0        : broader Morlet kernel omega0=5.0
  4. Kernel_Narrow_w10.0      : narrower Morlet kernel omega0=10.0
  5. Freq_LowerAlpha_9Hz      : fixed 9.0 Hz, omega0=7.5
  6. Freq_UpperAlpha_11Hz     : fixed 11.0 Hz, omega0=7.5
  7. Subject_IAF_w7.5         : subject-specific IAF estimated strictly from split-A PSD [7.5, 13.0] Hz
  8. Second_Harmonic_C2       : 2nd circular moment C2(tau) with exact Gaussian F2(|rho|) and exp(2i arg rho)
"""
import os
import sys
import time
import argparse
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
from pacf_core_v7 import FS, CYCLES_COMMON, morlet_kernel, gaussian_C1

T = 2000
CYC = CYCLES_COMMON
NVALS_TEST = [4, 12]  # 16 s and 48 s


def gaussian_C2(r):
    """Exact 2nd circular moment F_2(r) = (1/2) r^2 2F1(1,1;3;r^2) = 1 + ((1-r^2)/r^2) ln(1-r^2)."""
    r = np.clip(np.asarray(r, dtype=float), 0.0, 1.0)
    z = r * r
    out = np.zeros_like(z)
    small = z < 1e-6
    mid = (~small) & (z < 1.0 - 1e-12)
    hi = z >= 1.0 - 1e-12
    out[small] = 0.5 * z[small] + (z[small] ** 2) / 6.0 + (z[small] ** 3) / 12.0
    out[mid] = 1.0 + ((1.0 - z[mid]) / z[mid]) * np.log1p(-z[mid])
    out[hi] = 1.0
    return out


def compute_fixed_kernel_condition(subjects_data, f0, omega0, harmonic=1, incoherent=False):
    """Compute (P, Y, A_M, A_N, A_E, A_mag) for all subjects under a fixed kernel (f0, omega0)."""
    h = morlet_kernel(FS, f0, omega0=omega0)
    Lv = T - len(h) + 1
    k = np.rint(CYC * FS / f0).astype(int)
    k = k[k < Lv]
    ML = (CYC[:len(k)] >= 0.5) & (CYC[:len(k)] <= 5.0)
    k_ml = k[ML]
    denom_base = (Lv - k_ml).astype(float)

    nfft_conv = next_fast_len(T + len(h) - 1)
    H_conv = fft(h, n=nfft_conv)
    nfft_ac = next_fast_len(2 * Lv)

    H_T = np.fft.fft(h, n=T)
    nf = T // 2 + 1
    H2 = np.abs(H_T[:nf]) ** 2
    F_map = gaussian_C1 if harmonic == 1 else gaussian_C2

    out = {ds: {n: None for n in NVALS_TEST} for ds in ["tdbrain", "dortmund"]}
    for ds in ["tdbrain", "dortmund"]:
        subs = sorted(subjects_data[ds].keys())
        N_sub = len(subs)
        res_n = {n: {k_col: np.empty((N_sub, 2)) for k_col in ["P", "Y", "M", "N", "E", "Mag"]} for n in NVALS_TEST}

        for si, sub in enumerate(subs):
            A, B_rev = subjects_data[ds][sub]  # each (12, 2, T)
            AB = np.concatenate([A, B_rev], axis=0)  # (24, 2, T)

            # Time-domain phase persistence
            Xf = fft(AB, n=nfft_conv, axis=-1)
            W_sig = ifft(Xf * H_conv[None, None, :], axis=-1)[:, :, len(h) - 1:len(h) - 1 + Lv]
            mag = np.abs(W_sig)
            u = np.where(mag > 1e-15, W_sig / np.maximum(mag, 1e-15), 0.0)
            if harmonic == 2:
                u = u * u
            Fu = fft(u, n=nfft_ac, axis=-1)
            ac_u = ifft(Fu * np.conj(Fu), axis=-1)[:, :, k_ml]  # (24, 2, L_ml)

            if not incoherent:
                acA_cum = np.cumsum(ac_u[:12], axis=0)
                acB_cum = np.cumsum(ac_u[12:], axis=0)
                for n in NVALS_TEST:
                    res_n[n]["P"][si] = np.abs(acA_cum[n - 1] / (float(n) * denom_base[None, :])).mean(axis=-1)
                    res_n[n]["Y"][si] = np.abs(acB_cum[n - 1] / (float(n) * denom_base[None, :])).mean(axis=-1)
            else:
                # Epoch-wise incoherent C1: mean_e |ac_e / denom_base|
                ep_c1 = np.abs(ac_u / denom_base[None, None, :]).mean(axis=-1)  # (24, 2)
                for n in NVALS_TEST:
                    res_n[n]["P"][si] = ep_c1[:n].mean(axis=0)
                    res_n[n]["Y"][si] = ep_c1[12:12 + n].mean(axis=0)

            # Analytic spectral estimators from split A
            XA = rfft(A, axis=-1)  # (12, 2, nf)
            W_spec = (np.abs(XA) ** 2) * H2[None, None, :]
            G = np.zeros((12, 2, T), dtype=complex)
            G[:, :, :nf] = W_spec
            ac_s = np.fft.ifft(G, axis=-1)
            E_pow = np.real(ac_s[:, :, 0])  # (12, 2)
            rho = ac_s[:, :, k_ml] / np.maximum(E_pow[:, :, None], 1e-30)  # (12, 2, L_ml)
            ab = np.abs(rho)
            F_ep = F_map(ab)
            pdir = np.where(ab > 1e-15, rho / np.maximum(ab, 1e-15), 0.0)
            if harmonic == 2:
                pdir = pdir * pdir
            M_ep = pdir * F_ep

            for n in NVALS_TEST:
                E_n = E_pow[:n]
                w_e = E_n / np.sum(E_n, axis=0, keepdims=True)
                rho_M = np.sum(w_e[:, :, None] * rho[:n], axis=0)
                rho_N = np.mean(rho[:n], axis=0)
                res_n[n]["M"][si] = F_map(np.abs(rho_M)).mean(axis=-1)
                res_n[n]["N"][si] = F_map(np.abs(rho_N)).mean(axis=-1)
                res_n[n]["E"][si] = np.abs(np.mean(M_ep[:n], axis=0)).mean(axis=-1)
                res_n[n]["Mag"][si] = np.mean(F_ep[:n], axis=0).mean(axis=-1)

        for n in NVALS_TEST:
            out[ds][n] = res_n[n]
    return out


def compute_iaf_condition(subjects_data, omega0=7.5):
    """Subject-specific IAF estimated strictly from split-A mean PSD peak in [7.5, 13.0] Hz."""
    freqs = np.fft.rfftfreq(T, d=1.0 / FS)
    nf = len(freqs)
    amask = (freqs >= 7.5) & (freqs <= 13.0)
    f_alpha = freqs[amask]

    out = {ds: {n: None for n in NVALS_TEST} for ds in ["tdbrain", "dortmund"]}
    iaf_stats = []

    for ds in ["tdbrain", "dortmund"]:
        subs = sorted(subjects_data[ds].keys())
        N_sub = len(subs)
        res_n = {n: {k_col: np.empty((N_sub, 2)) for k_col in ["P", "Y", "M", "N", "E", "Mag"]} for n in NVALS_TEST}

        for si, sub in enumerate(subs):
            A, B_rev = subjects_data[ds][sub]
            # Estimate IAF strictly from split A (first 12 epochs, O1+O2 mean PSD)
            XA = rfft(A, axis=-1)
            S_A = (np.abs(XA) ** 2).mean(axis=(0, 1))  # (nf,)
            f_iaf = float(f_alpha[np.argmax(S_A[amask])])
            iaf_stats.append((ds, f_iaf))

            h = morlet_kernel(FS, f_iaf, omega0=omega0)
            Lv = T - len(h) + 1
            k = np.rint(CYC * FS / f_iaf).astype(int)
            k = k[k < Lv]
            ML = (CYC[:len(k)] >= 0.5) & (CYC[:len(k)] <= 5.0)
            k_ml = k[ML]
            denom_base = (Lv - k_ml).astype(float)

            nfft_conv = next_fast_len(T + len(h) - 1)
            H_conv = fft(h, n=nfft_conv)
            nfft_ac = next_fast_len(2 * Lv)
            H_T = np.fft.fft(h, n=T)
            H2 = np.abs(H_T[:nf]) ** 2

            AB = np.concatenate([A, B_rev], axis=0)
            Xf = fft(AB, n=nfft_conv, axis=-1)
            W_sig = ifft(Xf * H_conv[None, None, :], axis=-1)[:, :, len(h) - 1:len(h) - 1 + Lv]
            mag = np.abs(W_sig)
            u = np.where(mag > 1e-15, W_sig / np.maximum(mag, 1e-15), 0.0)
            Fu = fft(u, n=nfft_ac, axis=-1)
            ac_u = ifft(Fu * np.conj(Fu), axis=-1)[:, :, k_ml]
            acA_cum = np.cumsum(ac_u[:12], axis=0)
            acB_cum = np.cumsum(ac_u[12:], axis=0)

            W_spec = (np.abs(XA) ** 2) * H2[None, None, :]
            G = np.zeros((12, 2, T), dtype=complex)
            G[:, :, :nf] = W_spec
            ac_s = np.fft.ifft(G, axis=-1)
            E_pow = np.real(ac_s[:, :, 0])
            rho = ac_s[:, :, k_ml] / np.maximum(E_pow[:, :, None], 1e-30)
            ab = np.abs(rho)
            F_ep = gaussian_C1(ab)
            pdir = np.where(ab > 1e-15, rho / np.maximum(ab, 1e-15), 0.0)
            M_ep = pdir * F_ep

            for n in NVALS_TEST:
                res_n[n]["P"][si] = np.abs(acA_cum[n - 1] / (float(n) * denom_base[None, :])).mean(axis=-1)
                res_n[n]["Y"][si] = np.abs(acB_cum[n - 1] / (float(n) * denom_base[None, :])).mean(axis=-1)
                E_n = E_pow[:n]
                w_e = E_n / np.sum(E_n, axis=0, keepdims=True)
                rho_M = np.sum(w_e[:, :, None] * rho[:n], axis=0)
                rho_N = np.mean(rho[:n], axis=0)
                res_n[n]["M"][si] = gaussian_C1(np.abs(rho_M)).mean(axis=-1)
                res_n[n]["N"][si] = gaussian_C1(np.abs(rho_N)).mean(axis=-1)
                res_n[n]["E"][si] = np.abs(np.mean(M_ep[:n], axis=0)).mean(axis=-1)
                res_n[n]["Mag"][si] = np.mean(F_ep[:n], axis=0).mean(axis=-1)

        for n in NVALS_TEST:
            out[ds][n] = res_n[n]
    df_iaf = pd.DataFrame(iaf_stats, columns=["dataset", "IAF"])
    print(f"  IAF summary: {df_iaf.groupby('dataset')['IAF'].agg(['mean', 'std', 'median']).round(2).to_dict()}", flush=True)
    return out


def eval_condition_bootstrap(data_dict, primary_ep_key="E", B=2000, seed=20263300):
    """Evaluate external transfer (both directions) at n=4 (16s) and n=12 (48s) with joint both-cohort bootstrap."""
    rng = np.random.default_rng(seed)
    n_td = data_dict["tdbrain"][12]["Y"].shape[0]
    n_do = data_dict["dortmund"][12]["Y"].shape[0]

    def run_once(n, idx_td, idx_do):
        idx_map = {"tdbrain": idx_td, "dortmund": idx_do}
        dir_vals = []
        for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
            tr = data_dict[tr_ds][n]
            te = data_dict[te_ds][n]
            itr = idx_map[tr_ds]
            ite = idx_map[te_ds]
            ntr, nte = len(itr), len(ite)
            one_tr, one_te = np.ones(ntr), np.ones(nte)
            Yte = te["Y"][ite]  # (nte, 2)
            models = [
                ("P", ["P"]), ("M", ["M"]), ("N", ["N"]), ("A", [primary_ep_key]),
                ("MP", ["M", "P"]), ("NP", ["N", "P"]), ("AP", [primary_ep_key, "P"]),
            ]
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
            dir_vals.append((
                g("P", "A"), g("P", "M"), g("M", "MP"), g("N", "NP"), g("A", "AP"),
                g("M", "MP") - g("A", "AP"), g("M", "MP") - g("N", "NP"), g("M", "A")
            ))
        return np.mean(dir_vals, axis=0)

    keys = ["G_P_to_A", "G_P_to_M", "G_M", "G_N", "G_A", "Delta_M_A", "Delta_M_N", "G_M_to_A"]
    rows = []
    idx_td_full = np.arange(n_td)
    idx_do_full = np.arange(n_do)

    for n in NVALS_TEST:
        pt = run_once(n, idx_td_full, idx_do_full)
        boots = np.empty((B, len(keys)))
        for b in range(B):
            it = rng.integers(0, n_td, n_td)
            idd = rng.integers(0, n_do, n_do)
            boots[b] = run_once(n, it, idd)
        row = dict(n_epochs=n, duration_s=4 * n, primary_est=primary_ep_key)
        for j, k in enumerate(keys):
            row[k] = float(pt[j])
            row[f"{k}_lo"] = float(np.percentile(boots[:, j], 2.5))
            row[f"{k}_hi"] = float(np.percentile(boots[:, j], 97.5))
        rows.append(row)
    return rows


def main(B=2000):
    v30 = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    v30 = v30[v30.valid_24].copy()
    valid_subs = {ds: set(v30[v30.dataset == ds]["subject"].astype(str).unique()) for ds in ["tdbrain", "dortmund"]}

    print("Loading common24 raw epochs into memory (570 + 606 subjects)...", flush=True)
    t0 = time.time()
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
    print(f"Loaded {len(subjects_data['tdbrain'])} + {len(subjects_data['dortmund'])} subjects in {time.time()-t0:.1f}s", flush=True)

    specs = [
        ("1_Primary_10Hz_w7.5_coh",    dict(type="fixed", f0=10.0, omega0=7.5, harmonic=1, incoherent=False), "E"),
        ("2_Incoherent_Target_C1",     dict(type="fixed", f0=10.0, omega0=7.5, harmonic=1, incoherent=True),  "Mag"),
        ("3_Kernel_Broad_w5.0",        dict(type="fixed", f0=10.0, omega0=5.0, harmonic=1, incoherent=False), "E"),
        ("4_Kernel_Narrow_w10.0",      dict(type="fixed", f0=10.0, omega0=10.0, harmonic=1, incoherent=False), "E"),
        ("5_Freq_LowerAlpha_9Hz",      dict(type="fixed", f0=9.0,  omega0=7.5, harmonic=1, incoherent=False), "E"),
        ("6_Freq_UpperAlpha_11Hz",     dict(type="fixed", f0=11.0, omega0=7.5, harmonic=1, incoherent=False), "E"),
        ("7_Subject_IAF_w7.5",         dict(type="iaf",   omega0=7.5),                                        "E"),
        ("8_Second_Harmonic_C2",       dict(type="fixed", f0=10.0, omega0=7.5, harmonic=2, incoherent=False), "E"),
    ]

    all_rows = []
    for ci, (cname, cfg, primary_key) in enumerate(specs):
        ts = time.time()
        if cfg["type"] == "fixed":
            dd = compute_fixed_kernel_condition(
                subjects_data, cfg["f0"], cfg["omega0"], harmonic=cfg["harmonic"], incoherent=cfg["incoherent"]
            )
        else:
            dd = compute_iaf_condition(subjects_data, omega0=cfg["omega0"])
        res_rows = eval_condition_bootstrap(dd, primary_ep_key=primary_key, B=B, seed=20263300 + ci)
        for r in res_rows:
            r["condition"] = cname
            all_rows.append(r)
        r48 = [r for r in res_rows if r["duration_s"] == 48][0]
        print(f"  {cname} ({time.time()-ts:.1f}s) | 48s: P->A={100*r48['G_P_to_A']:.2f}% [{100*r48['G_P_to_A_lo']:.2f},{100*r48['G_P_to_A_hi']:.2f}] | "
              f"G_M={100*r48['G_M']:.2f}% -> G_N={100*r48['G_N']:.2f}% -> G_A={100*r48['G_A']:.2f}% | "
              f"Delta={100*r48['Delta_M_A']:.2f}pp [{100*r48['Delta_M_A_lo']:.2f},{100*r48['Delta_M_A_hi']:.2f}]", flush=True)

    df = pd.DataFrame(all_rows)
    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        df.to_csv(os.path.join(out_dir, "V33_GENERALITY_STRESS_TESTS.csv"), index=False)

    print("\n=== GENERALITY STRESS TEST SUMMARY (48 s, %) ===", flush=True)
    d48 = df[df.duration_s == 48].copy()
    for c in ["G_P_to_A", "G_P_to_A_lo", "G_P_to_A_hi", "G_M", "G_N", "G_A", "Delta_M_A", "Delta_M_A_lo", "Delta_M_A_hi", "G_M_to_A"]:
        d48[c] = (100.0 * d48[c]).round(2)
    print(d48[["condition", "primary_est", "G_P_to_A", "G_M", "G_N", "G_A", "Delta_M_A", "Delta_M_A_lo", "Delta_M_A_hi", "G_M_to_A"]].to_string(index=False), flush=True)
    print("\nSaved V33 canonical CSV.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    main(B=args.B)
