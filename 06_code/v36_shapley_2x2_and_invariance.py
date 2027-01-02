# -*- coding: utf-8 -*-
"""v36 Complete 2x2 Shapley Decomposition (A_M, A_W, A_N, A_E),
Epoch-Wise Amplitude-Rescaling Invariance & Continuous alpha-Path Verification,
and Exact First-Order Taylor Shift (including F1'(|rho_N|)).

Strict overlap-free cohort (TDBRAIN n=570, Dortmund n=606), 5,000 joint both-cohort bootstrap.
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from scipy.fft import rfft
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
ALPHAS_PATH = [0.0, 0.25, 0.5, 0.75, 1.0]


def gaussian_C1_deriv(r):
    """Exact derivative F1'(r) = (pi/4) * [2F1(1/2,1/2;2;r^2) + (r^2/4)*2F1(3/2,3/2;3;r^2)]."""
    r = np.clip(np.asarray(r, dtype=float), 0.0, 1.0 - 1e-12)
    z = r * r
    return (np.pi / 4.0) * (hyp2f1(0.5, 0.5, 2.0, z) + 0.25 * z * hyp2f1(1.5, 1.5, 3.0, z))


def phi_complex(rho):
    """Complex circular moment map Phi(z) = F1(|z|) * z/|z|, Phi(0) = 0."""
    ab = np.abs(rho)
    F = gaussian_C1(ab)
    return np.where(ab > 1e-15, (rho / np.maximum(ab, 1e-15)) * F, 0.0)


def compute_all_v36():
    # Numerical check of F1'(r) against finite difference
    r_test = np.linspace(0.05, 0.95, 19)
    eps = 1e-6
    fd = (gaussian_C1(r_test + eps) - gaussian_C1(r_test - eps)) / (2 * eps)
    err_fp = np.max(np.abs(gaussian_C1_deriv(r_test) - fd))
    print(f"F1'(r) analytic vs central finite-diff max error = {err_fp:.3e}", flush=True)
    assert err_fp < 1e-9

    h = morlet_kernel(FS, F0, omega0=OMEGA)
    H = np.fft.fft(h, n=T)
    kk = np.rint(CYC * FS / F0).astype(int)
    kk = kk[kk < T]
    ML = (CYC[:len(kk)] >= 0.5) & (CYC[:len(kk)] <= 5.0)
    k_ml = kk[ML]
    nf = T // 2 + 1
    H2 = np.abs(H[:nf]) ** 2

    base = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    valid_subs = {ds: set(base[(base.dataset == ds) & (base.valid_24)]["subject"].astype(str).unique())
                  for ds in ["tdbrain", "dortmund"]}

    rows = []
    max_invar_err = 0.0
    max_diff_id_err = 0.0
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

            X = rfft(A, axis=-1)  # (12, 2, nf)
            W = (np.abs(X) ** 2) * H2[None, None, :]
            G = np.zeros((12, 2, T), dtype=complex)
            G[:, :, :nf] = W
            ac = np.fft.ifft(G, axis=-1)
            E_pow = np.real(ac[:, :, 0])  # proportional to sum_m W_e(m) / T
            rho = ac[:, :, k_ml] / np.maximum(E_pow[:, :, None], 1e-30)  # (12, 2, 46)
            Phi_ep = phi_complex(rho)  # (12, 2, 46)

            # Verify epoch-wise rescaling invariance x'_e = x_e / sqrt(E_e) => A'_M == A_N
            A_rescaled = A / np.sqrt(np.maximum(E_pow[:, :, None], 1e-30))
            Xr = rfft(A_rescaled, axis=-1)
            Wr = (np.abs(Xr) ** 2) * H2[None, None, :]
            Gr = np.zeros((2, T), dtype=complex)
            Gr[:, :nf] = Wr.mean(axis=0)
            acr = np.fft.ifft(Gr, axis=-1)
            rho_M_rescaled = acr[:, k_ml] / np.maximum(np.real(acr[:, 0:1]), 1e-30)
            invar_err = float(np.max(np.abs(rho_M_rescaled - rho.mean(axis=0))))
            if invar_err > max_invar_err:
                max_invar_err = invar_err

            # Verify continuous alpha-path differential identity at alpha=0.5:
            # d rho_alpha / d alpha == -Cov_{w_alpha}(log E_e, rho_e)
            da = 1e-6
            logE = np.log(np.maximum(E_pow, 1e-30))
            def rho_alpha(al, n_ep):
                w = np.exp((1.0 - al) * logE[:n_ep])
                w = w / w.sum(axis=0, keepdims=True)
                return np.sum(w[:, :, None] * rho[:n_ep], axis=0), w
            rp, _ = rho_alpha(0.5 + da, 12)
            rm, _ = rho_alpha(0.5 - da, 12)
            r0, w0 = rho_alpha(0.5, 12)
            num_deriv = (rp - rm) / (2 * da)
            logE_bar = np.sum(w0 * logE, axis=0, keepdims=True)
            cov_w = np.sum(w0[:, :, None] * (logE - logE_bar)[:, :, None] * rho, axis=0)
            diff_err = float(np.max(np.abs(num_deriv - (-cov_w))))
            if diff_err > max_diff_id_err:
                max_diff_id_err = diff_err

            for n in NVALS:
                E_n = E_pow[:n]
                rho_n = rho[:n]
                Phi_n = Phi_ep[:n]
                w_e = E_n / np.sum(E_n, axis=0, keepdims=True)  # (n, 2)

                # 2x2 factorial cells
                rho_M = np.sum(w_e[:, :, None] * rho_n, axis=0)  # (2, 46)
                rho_N = np.mean(rho_n, axis=0)                   # (2, 46)
                A_M = np.abs(phi_complex(rho_M)).mean(axis=-1)   # == gaussian_C1(|rho_M|)
                A_W = np.abs(np.sum(w_e[:, :, None] * Phi_n, axis=0)).mean(axis=-1)
                A_N = np.abs(phi_complex(rho_N)).mean(axis=-1)
                A_E = np.abs(np.mean(Phi_n, axis=0)).mean(axis=-1)

                # Continuous alpha path A_alpha = F1(|rho_alpha|)
                A_al = {}
                for al in ALPHAS_PATH:
                    ra, _ = rho_alpha(al, n)
                    A_al[al] = gaussian_C1(np.abs(ra)).mean(axis=-1)

                # Exact 1st-order Taylor approximation for A_M - A_N including F1'(|rho_N|)
                E_bar = np.mean(E_n, axis=0, keepdims=True)
                cov_exact = np.mean((E_n - E_bar)[:, :, None] * rho_n, axis=0) / E_bar[0, :, None]
                ab_N = np.abs(rho_N)
                dir_N = np.where(ab_N > 1e-15, rho_N / np.maximum(ab_N, 1e-15), 0.0)
                drho_1st = np.real(cov_exact * np.conj(dir_N))          # 1st-order shift in |rho|
                dA_taylor = (gaussian_C1_deriv(ab_N) * drho_1st).mean(axis=-1)  # 1st-order shift in F1(|rho|)

                for c in [0, 1]:
                    row = dict(
                        dataset=ds, subject=sub, channel=("O1", "O2")[c], n_epochs=n,
                        A_M=float(A_M[c]), A_W=float(A_W[c]), A_N=float(A_N[c]), A_E=float(A_E[c]),
                        dA_taylor_F1p=float(dA_taylor[c]),
                        drho_1st=float(drho_1st[c].mean()),
                    )
                    for al in ALPHAS_PATH:
                        row[f"A_al_{int(round(100*al)):03d}"] = float(A_al[al][c])
                    rows.append(row)
        print(f"computed {ds} ({time.time()-t0:.1f}s)", flush=True)

    print(f"RESCALING INVARIANCE max |rho_M(x/sqrt(E)) - rho_N(x)| = {max_invar_err:.3e}", flush=True)
    print(f"ALPHA-PATH DIFFERENTIAL IDENTITY max |d rho_a/da + Cov_wa(logE,rho)| = {max_diff_id_err:.3e}", flush=True)
    assert max_invar_err < 1e-13 and max_diff_id_err < 1e-8

    df_new = pd.DataFrame(rows)
    b_valid = base[base.valid_24].drop(columns=["A_N"], errors="ignore").copy()
    m = b_valid.merge(df_new, on=["dataset", "subject", "channel", "n_epochs"], how="left")

    # Verify exact Taylor match at 48 s
    r48 = m[m.n_epochs == 12].copy()
    r48["dA_emp"] = r48["A_M"] - r48["A_N"]
    for ds in ["tdbrain", "dortmund"]:
        g = r48[r48.dataset == ds]
        r_old = np.corrcoef(g["dA_emp"], g["drho_1st"])[0, 1]
        r_new = np.corrcoef(g["dA_emp"], g["dA_taylor_F1p"])[0, 1]
        slope_old = np.polyfit(g["drho_1st"], g["dA_emp"], 1)[0]
        slope_new = np.polyfit(g["dA_taylor_F1p"], g["dA_emp"], 1)[0]
        rmse_old = np.sqrt(np.mean((g["dA_emp"] - g["drho_1st"]) ** 2))
        rmse_new = np.sqrt(np.mean((g["dA_emp"] - g["dA_taylor_F1p"]) ** 2))
        print(f"[48s Taylor {ds}] without F1': r={r_old:.4f}, slope={slope_old:.4f}, RMSE={rmse_old:.5f} | "
              f"WITH F1'(|rho_N|): r={r_new:.4f}, slope={slope_new:.4f}, RMSE={rmse_new:.5f}", flush=True)

    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        m.to_csv(os.path.join(out_dir, "V36_SHAPLEY_RAW.csv"), index=False)
    return m


def run_bootstrap_v36(m, B=5000):
    # Pre-extract fast arrays per (ds, n)
    cols = ["P_n", "Y_n", "A_M", "A_W", "A_N", "A_E", "A_al_000", "A_al_025", "A_al_050", "A_al_075", "A_al_100"]
    data = {}
    for ds in ["tdbrain", "dortmund"]:
        for n in NVALS:
            g = m[(m.dataset == ds) & (m.n_epochs == n)]
            s_ord = sorted(g["subject"].unique())
            rec = {}
            for ch in ["O1", "O2"]:
                h_df = g[g.channel == ch].set_index("subject").loc[s_ord]
                rec[ch] = {c: h_df[c].to_numpy() for c in cols}
            data[(ds, n)] = rec

    models = [
        ("P", ["P_n"]),
        ("M", ["A_M"]), ("MP", ["A_M", "P_n"]),
        ("W", ["A_W"]), ("WP", ["A_W", "P_n"]),
        ("N", ["A_N"]), ("NP", ["A_N", "P_n"]),
        ("E", ["A_E"]), ("EP", ["A_E", "P_n"]),
        ("a000", ["A_al_000"]), ("a000P", ["A_al_000", "P_n"]),
        ("a025", ["A_al_025"]), ("a025P", ["A_al_025", "P_n"]),
        ("a050", ["A_al_050"]), ("a050P", ["A_al_050", "P_n"]),
        ("a075", ["A_al_075"]), ("a075P", ["A_al_075", "P_n"]),
        ("a100", ["A_al_100"]), ("a100P", ["A_al_100", "P_n"]),
    ]

    def eval_pair(tr_ds, te_ds, n, itr, ite):
        tr, te = data[(tr_ds, n)], data[(te_ds, n)]
        ntr, nte = len(itr), len(ite)
        one_tr, one_te = np.ones(ntr), np.ones(nte)
        Yte = np.column_stack([te["O1"]["Y_n"][ite], te["O2"]["Y_n"][ite]])
        R = {}
        for mname, feats in models:
            pr = np.empty((nte, 2))
            for j, ch in enumerate(["O1", "O2"]):
                dtr, dte = tr[ch], te[ch]
                ytr = dtr["Y_n"][itr]
                Xtr = np.column_stack([one_tr] + [dtr[f][itr] for f in feats])
                Xte = np.column_stack([one_te] + [dte[f][ite] for f in feats])
                coef = np.linalg.solve(Xtr.T @ Xtr, Xtr.T @ ytr)
                pr[:, j] = Xte @ coef
            R[mname] = float(np.mean((Yte - pr) ** 2))
        g = lambda a, b: 1.0 - R[b] / R[a]
        G_M, G_W, G_N, G_E = g("M", "MP"), g("W", "WP"), g("N", "NP"), g("E", "EP")
        D_weight = 0.5 * ((G_M - G_N) + (G_W - G_E))
        D_nonlinear = 0.5 * ((G_M - G_W) + (G_N - G_E))
        I_int = (G_M - G_N) - (G_W - G_E)
        # Also Shapley decomposition of direct predictive error reduction (1 - R_E/R_M style via common denom R_P, and direct R)
        D_pred_weight = 0.5 * ((R["M"] - R["N"]) + (R["W"] - R["E"])) / R["M"]
        D_pred_nonlin = 0.5 * ((R["M"] - R["W"]) + (R["N"] - R["E"])) / R["M"]
        return dict(
            G_P_to_M=g("P", "M"), G_P_to_W=g("P", "W"), G_P_to_N=g("P", "N"), G_P_to_E=g("P", "E"),
            G_M=G_M, G_W=G_W, G_N=G_N, G_E=G_E,
            Delta_tot=G_M - G_E,
            D_weight=D_weight, D_nonlinear=D_nonlinear, I_int=I_int,
            weight_share=D_weight / (G_M - G_E) if abs(G_M - G_E) > 1e-9 else np.nan,
            G_M_to_W=g("M", "W"), G_W_to_E=g("W", "E"), G_M_to_N=g("M", "N"), G_N_to_E=g("N", "E"), G_M_to_E=g("M", "E"),
            D_pred_weight=D_pred_weight, D_pred_nonlin=D_pred_nonlin,
            G_al_000=g("a000", "a000P"), G_al_025=g("a025", "a025P"),
            G_al_050=g("a050", "a050P"), G_al_075=g("a075", "a075P"), G_al_100=g("a100", "a100P"),
            GP_al_000=g("P", "a000"), GP_al_025=g("P", "a025"),
            GP_al_050=g("P", "a050"), GP_al_075=g("P", "a075"), GP_al_100=g("P", "a100"),
        )

    idx_full = {"tdbrain": np.arange(570), "dortmund": np.arange(606)}
    pt_rows = []
    for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
        for n in NVALS:
            res = eval_pair(tr_ds, te_ds, n, idx_full[tr_ds], idx_full[te_ds])
            pt_rows.append(dict(train=tr_ds, test=te_ds, n_epochs=n, duration_s=4*n, **res))
    df_pt = pd.DataFrame(pt_rows)

    print("\n=== 2x2 SHAPLEY DECOMPOSITION POINT ESTIMATES (avg both directions, %) ===", flush=True)
    show = ["G_M", "G_W", "G_N", "G_E", "Delta_tot", "D_weight", "D_nonlinear", "I_int", "G_P_to_W", "G_P_to_E"]
    print((100.0 * df_pt.groupby("duration_s")[show].mean()).round(3).to_string(), flush=True)

    print("\n=== CONTINUOUS ALPHA-PATH AT 48 s (avg both directions, %) ===", flush=True)
    a_cols = ["G_al_000", "G_al_025", "G_al_050", "G_al_075", "G_al_100",
              "GP_al_000", "GP_al_025", "GP_al_050", "GP_al_075", "GP_al_100"]
    print((100.0 * df_pt[df_pt.duration_s == 48][a_cols].mean()).round(3).to_string(), flush=True)

    # 5,000 joint both-cohort bootstrap
    keys = [
        "G_P_to_M", "G_P_to_W", "G_P_to_N", "G_P_to_E",
        "G_M", "G_W", "G_N", "G_E", "Delta_tot", "D_weight", "D_nonlinear", "I_int",
        "G_M_to_W", "G_W_to_E", "G_M_to_N", "G_N_to_E", "G_M_to_E",
        "D_pred_weight", "D_pred_nonlin",
        "G_al_000", "G_al_025", "G_al_050", "G_al_075", "G_al_100",
        "GP_al_000", "GP_al_025", "GP_al_050", "GP_al_075", "GP_al_100",
    ]
    boot_dur = {n: {k: np.empty(B) for k in keys} for n in NVALS}
    boot_all = {k: np.empty(B) for k in keys}
    rng = np.random.default_rng(20263600)
    t0 = time.time()

    for b in range(B):
        im = {"tdbrain": rng.integers(0, 570, 570), "dortmund": rng.integers(0, 606, 606)}
        acc_dur = {n: {k: [] for k in keys} for n in NVALS}
        acc_all = {k: [] for k in keys}
        for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
            for n in NVALS:
                res = eval_pair(tr_ds, te_ds, n, im[tr_ds], im[te_ds])
                for k in keys:
                    v = res[k]
                    acc_dur[n][k].append(v)
                    acc_all[k].append(v)
        for n in NVALS:
            for k in keys:
                boot_dur[n][k][b] = np.mean(acc_dur[n][k])
        for k in keys:
            boot_all[k][b] = np.mean(acc_all[k])
        if (b + 1) % 1000 == 0:
            print(f"bootstrap {b+1}/{B} ({time.time()-t0:.1f}s)", flush=True)

    ci_rows = []
    for n in NVALS:
        sub_pt = df_pt[df_pt.n_epochs == n]
        for k in keys:
            ci_rows.append(dict(
                scope=f"dur_{4*n}s", n_epochs=n, duration_s=4*n, metric=k,
                point=float(sub_pt[k].mean()),
                ci_lo=float(np.percentile(boot_dur[n][k], 2.5)),
                ci_hi=float(np.percentile(boot_dur[n][k], 97.5)),
            ))
    for k in keys:
        ci_rows.append(dict(
            scope="pooled_all", n_epochs=-1, duration_s=-1, metric=k,
            point=float(df_pt[k].mean()),
            ci_lo=float(np.percentile(boot_all[k], 2.5)),
            ci_hi=float(np.percentile(boot_all[k], 97.5)),
        ))
    df_ci = pd.DataFrame(ci_rows)

    print("\n=== 48-s SHAPLEY 2x2 BOOTSTRAP CIs (%) ===", flush=True)
    s48 = df_ci[(df_ci.scope == "dur_48s") & (df_ci.metric.isin([
        "G_M", "G_W", "G_N", "G_E", "Delta_tot", "D_weight", "D_nonlinear", "I_int",
        "G_P_to_M", "G_P_to_W", "G_P_to_N", "G_P_to_E", "G_M_to_W", "G_W_to_E", "G_M_to_N", "G_N_to_E", "G_M_to_E"
    ]))].copy()
    for c in ["point", "ci_lo", "ci_hi"]:
        s48[c] = (100.0 * s48[c]).round(3)
    print(s48[["metric", "point", "ci_lo", "ci_hi"]].to_string(index=False), flush=True)

    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        df_pt.to_csv(os.path.join(out_dir, "V36_SHAPLEY_POINT.csv"), index=False)
        df_ci.to_csv(os.path.join(out_dir, "V36_SHAPLEY_CI.csv"), index=False)
    print("Saved V36 canonical CSVs.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=5000)
    args = ap.parse_args()
    m = compute_all_v36()
    run_bootstrap_v36(m, B=args.B)
