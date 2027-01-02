# -*- coding: utf-8 -*-
"""v53 Complete 2x2 Target x Operator Interaction (Coherent C1 / Incoherent C1_bar x A_E / A_mag)
and Exact Circular Dispersion Identity Numerical Verification.

Uses the exact overlap-free cohort (TDBRAIN n=570, Dortmund n=606) and unified
5,000-draw paired both-cohort bootstrap (seed=42) to evaluate:
  - All 2x2 cells: G_E^coh, G_mag^coh, G_E^inc, G_mag^inc (plus G_M, G_N for both targets)
  - Simple contrasts: Delta_coh = G_mag^coh - G_E^coh, Delta_inc = G_E^inc - G_mag^inc
  - Crossover interaction: I = (G_mag^coh - G_E^coh) + (G_E^inc - G_mag^inc)
  - Also A_N vs A_mag crossover interaction: I_N = (G_mag^coh - G_N^coh) + (G_N^inc - G_mag^inc)
  - Exact Circular Dispersion Identity verification:
      A_mag(k)^2 - A_E(k)^2 == (2/n^2) sum_{e<j} |v_e||v_j| [1 - cos(theta_e - theta_j)]
    across all 1,176 participants, 2 channels, and 46 short lags.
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
from pacf_core_v7 import FS, CYCLES_COMMON, morlet_kernel, gaussian_C1

T = 2000
F0 = 10.0
OMEGA = 7.5
CYC = CYCLES_COMMON
B_BOOT = 5000


def main():
    t0 = time.time()
    v30 = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    v30 = v30[v30.valid_24].copy()
    valid_subs = {ds: sorted(v30[v30.dataset == ds]["subject"].astype(str).unique())
                  for ds in ["tdbrain", "dortmund"]}
    print(f"Subjects: TDBRAIN={len(valid_subs['tdbrain'])}, Dortmund={len(valid_subs['dortmund'])}", flush=True)

    h = morlet_kernel(FS, F0, omega0=OMEGA)
    Lv = T - len(h) + 1
    k = np.rint(CYC * FS / F0).astype(int)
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

    data = {}
    max_circ_disp_err = 0.0
    circ_disp_vals = {"tdbrain": [], "dortmund": []}

    for ds in ["tdbrain", "dortmund"]:
        subs = valid_subs[ds]
        N = len(subs)
        rec = {
            key: np.empty((N, 2))
            for key in ["P_coh", "Y_coh", "P_inc", "Y_inc", "M", "N", "E", "Mag"]
        }
        cache_dir = os.path.join(RES_PROJ, f"cache_{ds}")
        sub_to_fn = {}
        for fn in os.listdir(cache_dir):
            if fn.endswith(".npz"):
                sub_to_fn[fn.replace(".npz", "")] = fn

        for si, sub in enumerate(subs):
            fn = sub_to_fn.get(sub, None)
            if fn is None:
                # fallback scan
                for cand in os.listdir(cache_dir):
                    if cand.endswith(".npz") and sub in cand:
                        fn = cand
                        break
            z = np.load(os.path.join(cache_dir, fn), allow_pickle=True)
            d = z["data"].astype(float)
            A = d[:12]          # (12, 2, T)
            B = d[-12:][::-1]   # (12, 2, T)
            AB = np.concatenate([A, B], axis=0)  # (24, 2, T)

            # Time-domain Morlet phase persistence (both coherent & incoherent at n=12, 48 s)
            Xf = fft(AB, n=nfft_conv, axis=-1)
            W_sig = ifft(Xf * H_conv[None, None, :], axis=-1)[:, :, len(h) - 1:len(h) - 1 + Lv]
            mag = np.abs(W_sig)
            u = np.where(mag > 1e-15, W_sig / np.maximum(mag, 1e-15), 0.0)
            Fu = fft(u, n=nfft_ac, axis=-1)
            ac_u = ifft(Fu * np.conj(Fu), axis=-1)[:, :, k_ml]  # (24, 2, 46)

            # Coherent C1
            rec["P_coh"][si] = np.abs(ac_u[:12].sum(axis=0) / (12.0 * denom_base[None, :])).mean(axis=-1)
            rec["Y_coh"][si] = np.abs(ac_u[12:].sum(axis=0) / (12.0 * denom_base[None, :])).mean(axis=-1)
            # Incoherent C1_bar
            ep_c1 = np.abs(ac_u / denom_base[None, None, :]).mean(axis=-1)  # (24, 2)
            rec["P_inc"][si] = ep_c1[:12].mean(axis=0)
            rec["Y_inc"][si] = ep_c1[12:].mean(axis=0)

            # Fourier-magnitude-only spectral estimators from split A (n=12)
            XA = rfft(A, axis=-1)
            W_spec = (np.abs(XA) ** 2) * H2[None, None, :]
            G = np.zeros((12, 2, T), dtype=complex)
            G[:, :, :nf] = W_spec
            ac_s = np.fft.ifft(G, axis=-1)
            E_pow = np.real(ac_s[:, :, 0])  # (12, 2)
            rho = ac_s[:, :, k_ml] / np.maximum(E_pow[:, :, None], 1e-30)  # (12, 2, 46)
            ab = np.abs(rho)
            F_ep = gaussian_C1(ab)
            pdir = np.where(ab > 1e-15, rho / np.maximum(ab, 1e-15), 0.0)
            v_ep = pdir * F_ep  # v_e(k) = Phi_1(rho_e(k)), shape (12, 2, 46)

            w_e = E_pow / np.sum(E_pow, axis=0, keepdims=True)
            rho_M = np.sum(w_e[:, :, None] * rho, axis=0)
            rho_N = np.mean(rho, axis=0)
            AE_lag = np.abs(np.mean(v_ep, axis=0))         # (2, 46)
            AMag_lag = np.mean(np.abs(v_ep), axis=0)       # (2, 46)

            rec["M"][si] = gaussian_C1(np.abs(rho_M)).mean(axis=-1)
            rec["N"][si] = gaussian_C1(np.abs(rho_N)).mean(axis=-1)
            rec["E"][si] = AE_lag.mean(axis=-1)
            rec["Mag"][si] = AMag_lag.mean(axis=-1)

            # Verify EXACT Circular Dispersion Identity:
            # A_mag(k)^2 - A_E(k)^2 == (2/n^2) sum_{e<j} |v_e||v_j| [1 - cos(theta_e - theta_j)]
            lhs = AMag_lag ** 2 - AE_lag ** 2  # (2, 46)
            r_ep = np.abs(v_ep)                # (12, 2, 46)
            th_ep = np.angle(v_ep)             # (12, 2, 46)
            n_ep = 12
            rhs = np.zeros((2, len(k_ml)))
            for e in range(n_ep):
                for j in range(e + 1, n_ep):
                    rhs += r_ep[e] * r_ep[j] * (1.0 - np.cos(th_ep[e] - th_ep[j]))
            rhs *= (2.0 / (n_ep * n_ep))
            err = float(np.max(np.abs(lhs - rhs)))
            if err > max_circ_disp_err:
                max_circ_disp_err = err
            circ_disp_vals[ds].append(float(np.mean(lhs)))

        data[ds] = rec
        print(f"Computed {ds} in {time.time()-t0:.1f}s (mean A_mag^2 - A_E^2 = {np.mean(circ_disp_vals[ds]):.5f})", flush=True)

    print(f"EXACT CIRCULAR DISPERSION IDENTITY max |LHS - RHS| = {max_circ_disp_err:.3e}", flush=True)
    assert max_circ_disp_err < 1e-14

    # Unified 5,000-draw paired both-cohort bootstrap (seed=42, identical to V45!)
    n_td = len(valid_subs["tdbrain"])
    n_do = len(valid_subs["dortmund"])

    def eval_once(idx_td, idx_do):
        idx_map = {"tdbrain": idx_td, "dortmund": idx_do}
        dir_res = []
        for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
            tr, te = data[tr_ds], data[te_ds]
            itr, ite = idx_map[tr_ds], idx_map[te_ds]
            one_tr, one_te = np.ones(len(itr)), np.ones(len(ite))

            def mse_2ch(feats, y_key):
                Yte = te[y_key][ite]
                pr = np.empty_like(Yte)
                for j in range(2):
                    ytr = tr[y_key][itr, j]
                    Xtr = np.column_stack([one_tr] + [tr[f][itr, j] for f in feats])
                    Xte = np.column_stack([one_te] + [te[f][ite, j] for f in feats])
                    coef = np.linalg.solve(Xtr.T @ Xtr, Xtr.T @ ytr)
                    pr[:, j] = Xte @ coef
                return float(np.mean((Yte - pr) ** 2))

            res_d = {}
            for tgt, pk, yk in [("coh", "P_coh", "Y_coh"), ("inc", "P_inc", "Y_inc")]:
                rP = mse_2ch([pk], yk)
                for est in ["M", "N", "E", "Mag"]:
                    rS = mse_2ch([est], yk)
                    rSP = mse_2ch([est, pk], yk)
                    res_d[f"G_{est}_{tgt}"] = 1.0 - rSP / rS
                    res_d[f"P2{est}_{tgt}"] = 1.0 - rS / rP
            dir_res.append(res_d)

        # Average per-direction relative MSE reductions (exact V45 convention)
        out = {k: 0.5 * (dir_res[0][k] + dir_res[1][k]) for k in dir_res[0].keys()}
        # Simple contrasts & 2x2 crossover interactions
        out["Delta_coh_Mag_minus_E"] = out["G_Mag_coh"] - out["G_E_coh"]
        out["Delta_inc_E_minus_Mag"] = out["G_E_inc"] - out["G_Mag_inc"]
        out["Interaction_E_Mag"] = out["Delta_coh_Mag_minus_E"] + out["Delta_inc_E_minus_Mag"]

        out["Delta_coh_Mag_minus_N"] = out["G_Mag_coh"] - out["G_N_coh"]
        out["Delta_inc_N_minus_Mag"] = out["G_N_inc"] - out["G_Mag_inc"]
        out["Interaction_N_Mag"] = out["Delta_coh_Mag_minus_N"] + out["Delta_inc_N_minus_Mag"]

        out["Delta_coh_M_minus_E"] = out["G_M_coh"] - out["G_E_coh"]
        out["Delta_inc_M_minus_Mag"] = out["G_M_inc"] - out["G_Mag_inc"]
        return out

    pt = eval_once(np.arange(n_td), np.arange(n_do))
    keys = list(pt.keys())
    boots = np.empty((B_BOOT, len(keys)))
    rng = np.random.default_rng(42)
    tb = time.time()
    for b in range(B_BOOT):
        it = rng.integers(0, n_td, n_td)
        idd = rng.integers(0, n_do, n_do)
        res_b = eval_once(it, idd)
        boots[b] = [res_b[k] for k in keys]
        if (b + 1) % 1000 == 0:
            print(f"  bootstrap {b+1}/{B_BOOT} ({time.time()-tb:.1f}s)", flush=True)

    rows = []
    for j, k in enumerate(keys):
        arr = boots[:, j]
        p_pos = float(np.mean(arr <= 0.0))  # one-sided p for H0: effect <= 0
        p_two = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        rows.append(dict(
            metric=k,
            point_pct=100.0 * pt[k],
            ci_lo_pct=100.0 * float(np.percentile(arr, 2.5)),
            ci_hi_pct=100.0 * float(np.percentile(arr, 97.5)),
            ub95_pct=100.0 * float(np.percentile(arr, 95.0)),
            p_one_sided_gt0=p_pos,
            p_two_sided=p_two,
            max_circ_disp_err=max_circ_disp_err,
        ))
    df = pd.DataFrame(rows)
    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df.to_csv(os.path.join(out_d, "V53_OPERATOR_INTERACTION_2X2.csv"), index=False)

    print("\n=== 2x2 TARGET x OPERATOR INTERACTION (48 s, B=5000 paired bootstrap, seed=42) ===", flush=True)
    show_keys = [
        "G_M_coh", "G_N_coh", "G_E_coh", "G_Mag_coh",
        "G_M_inc", "G_N_inc", "G_E_inc", "G_Mag_inc",
        "Delta_coh_Mag_minus_E", "Delta_inc_E_minus_Mag", "Interaction_E_Mag",
        "Delta_coh_Mag_minus_N", "Delta_inc_N_minus_Mag", "Interaction_N_Mag",
        "P2E_coh", "P2Mag_coh", "P2E_inc", "P2Mag_inc",
    ]
    sub_df = df.set_index("metric").loc[show_keys].reset_index()
    print(sub_df[["metric", "point_pct", "ci_lo_pct", "ci_hi_pct", "p_one_sided_gt0", "p_two_sided"]].round(4).to_string(index=False), flush=True)
    print("\nSaved V53_OPERATOR_INTERACTION_2X2.csv successfully.", flush=True)


if __name__ == "__main__":
    main()
