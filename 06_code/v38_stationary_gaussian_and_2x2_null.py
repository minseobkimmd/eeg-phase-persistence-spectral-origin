# -*- coding: utf-8 -*-
"""v38 Subject-Specific Stationary Colored Gaussian Null (Priority 4)
and 50-Repeat 2x2 Phase-Randomization Factorial Suite (Priority 6).

Addresses Reviewer Major Comments 4 and 5 on the strict overlap-free cohort (TDBRAIN n=570, Dortmund n=606) at 48 s.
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


def phi_complex(rho):
    ab = np.abs(rho)
    F = gaussian_C1(ab)
    return np.where(ab > 1e-15, (rho / np.maximum(ab, 1e-15)) * F, 0.0)


def eval_external_48(d_td, d_do, p_key="P", y_key="Y"):
    """Evaluate external transfer (avg of both directions) for M, N, E, P at 48 s."""
    dat = {"tdbrain": d_td, "dortmund": d_do}
    models = [("P", [p_key]), ("M", ["M"]), ("N", ["N"]), ("E", ["E"]),
              ("MP", ["M", p_key]), ("NP", ["N", p_key]), ("EP", ["E", p_key])]
    dir_vals = []
    for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
        tr, te = dat[tr_ds], dat[te_ds]
        ntr, nte = tr[y_key].shape[0], te[y_key].shape[0]
        one_tr, one_te = np.ones(ntr), np.ones(nte)
        Yte = te[y_key]
        R = {}
        for mname, feats in models:
            pr = np.empty((nte, 2))
            for j in range(2):
                ytr = tr[y_key][:, j]
                Xtr = np.column_stack([one_tr] + [tr[f][:, j] for f in feats])
                Xte = np.column_stack([one_te] + [te[f][:, j] for f in feats])
                coef = np.linalg.solve(Xtr.T @ Xtr + 1e-12 * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
                pr[:, j] = Xte @ coef
            R[mname] = float(np.mean((Yte - pr) ** 2))
        g = lambda a, b: 1.0 - R[b] / R[a]
        G_M, G_N, G_E = g("M", "MP"), g("N", "NP"), g("E", "EP")
        dir_vals.append((g("P", "E"), g("P", "N"), g("P", "M"), G_M, G_N, G_E, G_M - G_N, G_M - G_E, g("M", "E")))
    m = np.mean(dir_vals, axis=0)
    return dict(G_P_to_E=m[0], G_P_to_N=m[1], G_P_to_M=m[2],
                G_M=m[3], G_N=m[4], G_E=m[5], Delta_M_N=m[6], Delta_M_E=m[7], G_M_to_E=m[8])


def run_part_a_stationary_gaussian_null(subjects_data, R_reps=10):
    """Generate continuous 96-s stationary colored Gaussian GP(0, S_i) per subject/channel
    from each subject's actual 24-epoch mean PSD, segment into 24 consecutive 4-s epochs,
    and compare burstiness diagnostics + external-transfer metrics against Real EEG."""
    print(f"\n=== PART A: Subject-Specific Stationary Colored Gaussian Null (R={R_reps} cohorts, 96-s continuous GP segmented to 24x4 s) ===", flush=True)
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

    T_long = 24 * T  # 48,000 samples = 96 s continuous
    freqs_4 = np.fft.rfftfreq(T, d=1.0 / FS)
    freqs_96 = np.fft.rfftfreq(T_long, d=1.0 / FS)
    nf_long = len(freqs_96)

    # Precompute each subject's continuous amplitude spectrum sqrt(S_i(f)) on the 96-s grid
    amp_long = {ds: [] for ds in ["tdbrain", "dortmund"]}
    sub_order = {ds: sorted(subjects_data[ds].keys()) for ds in ["tdbrain", "dortmund"]}
    for ds in ["tdbrain", "dortmund"]:
        for sub in sub_order[ds]:
            A, B_rev = subjects_data[ds][sub]
            AB = np.concatenate([A, B_rev], axis=0)  # (24, 2, T)
            X = rfft(AB, axis=-1)
            S_mean = (np.abs(X) ** 2).mean(axis=0)  # (2, nf)
            # Interpolate onto 96-s frequency grid
            s96 = np.vstack([np.interp(freqs_96, freqs_4, S_mean[c]) for c in [0, 1]])  # (2, nf_long)
            amp_long[ds].append(np.sqrt(np.maximum(s96, 0.0) / 2.0))
        amp_long[ds] = np.array(amp_long[ds])  # (N_sub, 2, nf_long)

    rng = np.random.default_rng(20263800)
    rep_rows = []
    t0 = time.time()

    for r in range(R_reps):
        cohorts = {}
        diag_stats = {}
        for ds in ["tdbrain", "dortmund"]:
            N_sub = len(sub_order[ds])
            P_arr = np.empty((N_sub, 2))
            Y_arr = np.empty((N_sub, 2))
            M_arr = np.empty((N_sub, 2))
            N_arr = np.empty((N_sub, 2))
            E_arr = np.empty((N_sub, 2))
            ecv_list, corr_er_list, dMN_list = [], [], []

            chunk = 30
            for s0 in range(0, N_sub, chunk):
                s1 = min(N_sub, s0 + chunk)
                m = s1 - s0
                amps = amp_long[ds][s0:s1]  # (m, 2, nf_long)
                zr = rng.standard_normal((m, 2, nf_long))
                zi = rng.standard_normal((m, 2, nf_long))
                spec = (zr + 1j * zi) * amps
                spec[:, :, 0] = 0.0
                spec[:, :, -1] = np.real(spec[:, :, -1])
                x_long = irfft(spec, n=T_long, axis=-1)  # (m, 2, 48000)
                # Segment into 24 consecutive 4-s epochs: (m, 24, 2, T)
                x_ep = x_long.reshape(m, 2, 24, T).transpose(0, 2, 1, 3)

                # Observed P (first 12) and Y (last 12)
                xf = x_ep.reshape(m * 24, 2, T)
                Xf = fft(xf, n=nfft_conv, axis=-1)
                W_sig = ifft(Xf * H_conv[None, None, :], axis=-1)[:, :, len(h) - 1:len(h) - 1 + Lv]
                mag = np.abs(W_sig)
                u = np.where(mag > 1e-15, W_sig / np.maximum(mag, 1e-15), 0.0)
                Fu = fft(u, n=nfft_ac, axis=-1)
                ac_u = ifft(Fu * np.conj(Fu), axis=-1)[:, :, k_ml].reshape(m, 24, 2, len(k_ml))
                P_arr[s0:s1] = np.abs(ac_u[:, :12].sum(axis=1) / (12.0 * denom_v[None, None, :])).mean(axis=-1)
                Y_arr[s0:s1] = np.abs(ac_u[:, 12:].sum(axis=1) / (12.0 * denom_v[None, None, :])).mean(axis=-1)

                # Analytic M, N, E from split A (first 12 epochs)
                XA = rfft(x_ep[:, :12], axis=-1)  # (m, 12, 2, nf)
                W_sp = (np.abs(XA) ** 2) * H2[None, None, None, :]
                G = np.zeros((m, 12, 2, T), dtype=complex)
                G[:, :, :, :nf] = W_sp
                ac_s = np.fft.ifft(G, axis=-1)
                E_pow = np.real(ac_s[:, :, :, 0])  # (m, 12, 2)
                rho = ac_s[:, :, :, k_ml] / np.maximum(E_pow[:, :, :, None], 1e-30)
                ab = np.abs(rho)
                Phi_ep = phi_complex(rho)

                w_e = E_pow / np.sum(E_pow, axis=1, keepdims=True)
                rho_M = np.sum(w_e[:, :, :, None] * rho, axis=1)
                rho_N = np.mean(rho, axis=1)
                AM = gaussian_C1(np.abs(rho_M)).mean(axis=-1)
                AN = gaussian_C1(np.abs(rho_N)).mean(axis=-1)
                AE = np.abs(np.mean(Phi_ep, axis=1)).mean(axis=-1)
                M_arr[s0:s1], N_arr[s0:s1], E_arr[s0:s1] = AM, AN, AE

                # Diagnostics
                ecv = np.std(E_pow, axis=1) / np.maximum(np.mean(E_pow, axis=1), 1e-30)  # (m, 2)
                mean_ab = ab.mean(axis=-1)  # (m, 12, 2)
                for ii in range(m):
                    for cc in [0, 1]:
                        ecv_list.append(float(ecv[ii, cc]))
                        dMN_list.append(float(AM[ii, cc] - AN[ii, cc]))
                        corr_er_list.append(float(np.corrcoef(E_pow[ii, :, cc], mean_ab[ii, :, cc])[0, 1]))

            cohorts[ds] = dict(P=P_arr, Y=Y_arr, M=M_arr, N=N_arr, E=E_arr)
            ecv_a, cer_a, dmn_a = np.array(ecv_list), np.array(corr_er_list), np.array(dMN_list)
            diag_stats[ds] = dict(
                E_cv_mean=float(ecv_a.mean()),
                corr_E_absrho_mean=float(cer_a.mean()),
                frac_corr_pos=float((cer_a > 0).mean()),
                dAM_AN_mean=float(dmn_a.mean()),
                frac_AM_gt_AN=float((dmn_a > 0).mean()),
            )

        ev = eval_external_48(cohorts["tdbrain"], cohorts["dortmund"])
        row = dict(rep=r, **ev)
        for ds in ["tdbrain", "dortmund"]:
            for k_d, v_d in diag_stats[ds].items():
                row[f"{ds}_{k_d}"] = v_d
        rep_rows.append(row)
        print(f"  stat-GP rep {r+1}/{R_reps} ({time.time()-t0:.1f}s): "
              f"CV={0.5*(row['tdbrain_E_cv_mean']+row['dortmund_E_cv_mean']):.3f}, "
              f"corr(E,|rho|)={0.5*(row['tdbrain_corr_E_absrho_mean']+row['dortmund_corr_E_absrho_mean']):.3f}, "
              f"AM-AN={0.5*(row['tdbrain_dAM_AN_mean']+row['dortmund_dAM_AN_mean']):.4f}, "
              f"G_M={100*row['G_M']:.2f}%, G_N={100*row['G_N']:.2f}%, G_E={100*row['G_E']:.2f}%, P->E={100*row['G_P_to_E']:.2f}%", flush=True)

    df_sg = pd.DataFrame(rep_rows)
    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        df_sg.to_csv(os.path.join(out_dir, "V38_STATIONARY_GAUSSIAN_NULL.csv"), index=False)

    print("\n=== SUBJECT-SPECIFIC STATIONARY GAUSSIAN NULL SUMMARY (mean ± SD across R=10 cohorts) ===", flush=True)
    for col in ["tdbrain_E_cv_mean", "dortmund_E_cv_mean", "tdbrain_corr_E_absrho_mean", "dortmund_corr_E_absrho_mean",
                "tdbrain_frac_corr_pos", "dortmund_frac_corr_pos", "tdbrain_dAM_AN_mean", "dortmund_dAM_AN_mean",
                "tdbrain_frac_AM_gt_AN", "dortmund_frac_AM_gt_AN",
                "G_P_to_E", "G_M", "G_N", "G_E", "Delta_M_N", "Delta_M_E", "G_M_to_E"]:
        mult = 100.0 if (col.startswith("G_") or col.startswith("Delta_") or "frac_" in col) else 1.0
        print(f"  {col:30s}: {mult*df_sg[col].mean():8.3f} ± {mult*df_sg[col].std(ddof=1):.3f}", flush=True)
    return df_sg


def run_part_b_50rep_2x2_factorial(subjects_data, R_reps=50):
    """50-repeat 2x2 phase-randomization factorial at 48 s with paired seed structure and interaction."""
    print(f"\n=== PART B: {R_reps}-Repeat 2x2 Phase-Randomization Factorial at 48 s ===", flush=True)
    raw = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    r48 = raw[(raw.valid_24) & (raw.n_epochs == 12)].copy()

    sub_order = {ds: sorted(subjects_data[ds].keys()) for ds in ["tdbrain", "dortmund"]}
    base_dat = {}
    for ds in ["tdbrain", "dortmund"]:
        N_sub = len(sub_order[ds])
        rec = {k: np.empty((N_sub, 2)) for k in ["Pr", "Yr", "M", "N", "E"]}
        for j, ch in enumerate(["O1", "O2"]):
            h_df = r48[(r48.dataset == ds) & (r48.channel == ch)].set_index("subject").loc[sub_order[ds]]
            rec["Pr"][:, j] = h_df["P_n"].to_numpy()
            rec["Yr"][:, j] = h_df["Y_n"].to_numpy()
            rec["M"][:, j] = h_df["A_psdpool"].to_numpy()
            rec["N"][:, j] = h_df["A_N"].to_numpy()
            rec["E"][:, j] = h_df["A_complex"].to_numpy()
        base_dat[ds] = rec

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

    # Precompute rfft of all 24 epochs per subject once!
    X_all = {}
    for ds in ["tdbrain", "dortmund"]:
        arr_list = []
        for sub in sub_order[ds]:
            A, B_rev = subjects_data[ds][sub]
            AB = np.concatenate([A, B_rev], axis=0)  # (24, 2, T)
            arr_list.append(rfft(AB, axis=-1))
        X_all[ds] = np.array(arr_list)  # (N_sub, 24, 2, nf)
    nf = X_all["tdbrain"].shape[-1]

    # Real-Real reference
    ev_rr = eval_external_48(base_dat["tdbrain"], base_dat["dortmund"], p_key="Pr", y_key="Yr")
    print(f"  REAL_REAL ref: P->E={100*ev_rr['G_P_to_E']:.2f}%, G_M={100*ev_rr['G_M']:.2f}%, "
          f"G_N={100*ev_rr['G_N']:.2f}%, G_E={100*ev_rr['G_E']:.2f}%, Delta={100*ev_rr['Delta_M_E']:.2f}pp", flush=True)

    rng = np.random.default_rng(20263850)
    rows = []
    t0 = time.time()

    for r in range(R_reps):
        null_dat = {}
        for ds in ["tdbrain", "dortmund"]:
            N_sub = len(sub_order[ds])
            Pn = np.empty((N_sub, 2))
            Yn = np.empty((N_sub, 2))
            chunk = 30
            for s0 in range(0, N_sub, chunk):
                s1 = min(N_sub, s0 + chunk)
                m = s1 - s0
                phi = rng.uniform(0.0, 2.0 * np.pi, size=(m, 24, nf))
                rot = np.exp(1j * phi)
                rot[:, :, 0] = 1.0
                rot[:, :, -1] = 1.0
                xr = irfft(X_all[ds][s0:s1] * rot[:, :, None, :], n=T, axis=-1).reshape(m * 24, 2, T)
                Xf = fft(xr, n=nfft_conv, axis=-1)
                W = ifft(Xf * H_conv[None, None, :], axis=-1)[:, :, len(h) - 1:len(h) - 1 + Lv]
                mag = np.abs(W)
                u = np.where(mag > 1e-15, W / np.maximum(mag, 1e-15), 0.0)
                Fu = fft(u, n=nfft_ac, axis=-1)
                ac = ifft(Fu * np.conj(Fu), axis=-1)[:, :, k_ml].reshape(m, 24, 2, len(k_ml))
                Pn[s0:s1] = np.abs(ac[:, :12].sum(axis=1) / (12.0 * denom_v[None, None, :])).mean(axis=-1)
                Yn[s0:s1] = np.abs(ac[:, 12:].sum(axis=1) / (12.0 * denom_v[None, None, :])).mean(axis=-1)
            d = dict(base_dat[ds])
            d["Pn"] = Pn
            d["Yn"] = Yn
            null_dat[ds] = d

        ev_nr = eval_external_48(null_dat["tdbrain"], null_dat["dortmund"], p_key="Pn", y_key="Yr")
        ev_rn = eval_external_48(null_dat["tdbrain"], null_dat["dortmund"], p_key="Pr", y_key="Yn")
        ev_nn = eval_external_48(null_dat["tdbrain"], null_dat["dortmund"], p_key="Pn", y_key="Yn")

        for cname, ev in [("1_REAL_REAL", ev_rr), ("2_NULL_A_REAL_B", ev_nr),
                          ("3_REAL_A_NULL_B", ev_rn), ("4_NULL_BOTH", ev_nn)]:
            rows.append(dict(rep=r, cell=cname, **ev))
        # Explicit 2x2 interaction on G_M and Delta_M_E: (RR - NR) - (RN - NN)
        rows.append(dict(
            rep=r, cell="5_INTERACTION_2x2",
            G_P_to_E=(ev_rr["G_P_to_E"] - ev_nr["G_P_to_E"]) - (ev_rn["G_P_to_E"] - ev_nn["G_P_to_E"]),
            G_P_to_N=(ev_rr["G_P_to_N"] - ev_nr["G_P_to_N"]) - (ev_rn["G_P_to_N"] - ev_nn["G_P_to_N"]),
            G_P_to_M=(ev_rr["G_P_to_M"] - ev_nr["G_P_to_M"]) - (ev_rn["G_P_to_M"] - ev_nn["G_P_to_M"]),
            G_M=(ev_rr["G_M"] - ev_nr["G_M"]) - (ev_rn["G_M"] - ev_nn["G_M"]),
            G_N=(ev_rr["G_N"] - ev_nr["G_N"]) - (ev_rn["G_N"] - ev_nn["G_N"]),
            G_E=(ev_rr["G_E"] - ev_nr["G_E"]) - (ev_rn["G_E"] - ev_nn["G_E"]),
            Delta_M_N=(ev_rr["Delta_M_N"] - ev_nr["Delta_M_N"]) - (ev_rn["Delta_M_N"] - ev_nn["Delta_M_N"]),
            Delta_M_E=(ev_rr["Delta_M_E"] - ev_nr["Delta_M_E"]) - (ev_rn["Delta_M_E"] - ev_nn["Delta_M_E"]),
            G_M_to_E=(ev_rr["G_M_to_E"] - ev_nr["G_M_to_E"]) - (ev_rn["G_M_to_E"] - ev_nn["G_M_to_E"]),
        ))
        if (r + 1) % 10 == 0:
            print(f"  2x2 rep {r+1}/{R_reps} ({time.time()-t0:.1f}s)", flush=True)

    df_2x2 = pd.DataFrame(rows)
    sum_rows = []
    for cell, g in df_2x2.groupby("cell"):
        rec = dict(cell=cell, n_reps=len(g))
        for c in ["G_P_to_E", "G_M", "G_N", "G_E", "Delta_M_E", "G_M_to_E"]:
            rec[f"{c}_mean"] = float(g[c].mean())
            rec[f"{c}_sd"] = float(g[c].std(ddof=1))
            rec[f"{c}_q025"] = float(np.percentile(g[c], 2.5))
            rec[f"{c}_q975"] = float(np.percentile(g[c], 97.5))
        sum_rows.append(rec)
    df_sum = pd.DataFrame(sum_rows)

    print("\n=== 50-REPEAT 2x2 PHASE-RANDOMIZATION FACTORIAL SUMMARY (48 s, %) ===", flush=True)
    for _, r in df_sum.iterrows():
        print(f"  {r.cell:20s}: P->E={100*r.G_P_to_E_mean:+6.2f}±{100*r.G_P_to_E_sd:.2f} | "
              f"G_M={100*r.G_M_mean:+6.2f}±{100*r.G_M_sd:.2f} [{100*r.G_M_q025:+.2f},{100*r.G_M_q975:+.2f}] | "
              f"G_E={100*r.G_E_mean:+6.2f}±{100*r.G_E_sd:.2f} | "
              f"Delta={100*r.Delta_M_E_mean:+6.2f}±{100*r.Delta_M_E_sd:.2f} [{100*r.Delta_M_E_q025:+.2f},{100*r.Delta_M_E_q975:+.2f}]", flush=True)

    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        df_2x2.to_csv(os.path.join(out_dir, "V38_2X2_FACTORIAL_50REP_RAW.csv"), index=False)
        df_sum.to_csv(os.path.join(out_dir, "V38_2X2_FACTORIAL_50REP_SUMMARY.csv"), index=False)
    print("Saved V38 canonical CSVs.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sg_reps", type=int, default=10)
    ap.add_argument("--fac_reps", type=int, default=50)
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

    run_part_a_stationary_gaussian_null(subjects_data, R_reps=args.sg_reps)
    run_part_b_50rep_2x2_factorial(subjects_data, R_reps=args.fac_reps)


if __name__ == "__main__":
    main()
