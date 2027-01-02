# -*- coding: utf-8 -*-
"""v39 Myrov et al. (2024) Original Plateau-Trimmed Lifetime & Full-Sum Lifetime
under Spectral Averaging Order (L_M vs L_N vs L_E vs Direct Phase L_P).

Addresses Reviewer Section 2.2 / Priority 7 on the strict overlap-free cohort (TDBRAIN n=570, Dortmund n=606)
at 16 s (n=4) and 48 s (n=12), 2,000 joint both-cohort bootstrap.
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
from pacf_core_v7 import FS, CYCLES_COMMON, morlet_kernel, gaussian_C1, lifetime_from_curve

T = 2000
F0 = 10.0
OMEGA = 7.5
CYC = CYCLES_COMMON  # 0.0 .. 16.0 cycles (161 lags)
NVALS_TEST = [4, 12]  # 16 s and 48 s


def phi_complex(rho):
    ab = np.abs(rho)
    F = gaussian_C1(ab)
    return np.where(ab > 1e-15, (rho / np.maximum(ab, 1e-15)) * F, 0.0)


def eval_boot(data_dict, B=2000, seed=20263900):
    rng = np.random.default_rng(seed)
    n_td = data_dict["tdbrain"][12]["Y"].shape[0]
    n_do = data_dict["dortmund"][12]["Y"].shape[0]
    models = [("P", ["P"]), ("M", ["M"]), ("N", ["N"]), ("E", ["E"]),
              ("MP", ["M", "P"]), ("NP", ["N", "P"]), ("EP", ["E", "P"])]
    keys = ["G_P_to_M", "G_P_to_N", "G_P_to_E", "G_M", "G_N", "G_E", "Delta_M_N", "Delta_M_E", "G_M_to_E"]

    def run_once(n, idx_td, idx_do):
        im = {"tdbrain": idx_td, "dortmund": idx_do}
        dvals = []
        for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
            tr, te = data_dict[tr_ds][n], data_dict[te_ds][n]
            itr, ite = im[tr_ds], im[te_ds]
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
            dvals.append([g("P", "M"), g("P", "N"), g("P", "E"), G_M, G_N, G_E, G_M - G_N, G_M - G_E, g("M", "E")])
        return np.mean(dvals, axis=0)

    idx_td_f, idx_do_f = np.arange(n_td), np.arange(n_do)
    rows = []
    for n in NVALS_TEST:
        pt = run_once(n, idx_td_f, idx_do_f)
        boots = np.empty((B, len(keys)))
        for b in range(B):
            boots[b] = run_once(n, rng.integers(0, n_td, n_td), rng.integers(0, n_do, n_do))
        for j, k in enumerate(keys):
            rows.append(dict(n_epochs=n, duration_s=4*n, metric=k,
                             point=float(pt[j]),
                             ci_lo=float(np.percentile(boots[:, j], 2.5)),
                             ci_hi=float(np.percentile(boots[:, j], 97.5))))
    return rows


def main(B=2000):
    raw = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    valid_subs = {ds: sorted(raw[(raw.dataset == ds) & (raw.valid_24)]["subject"].astype(str).unique())
                  for ds in ["tdbrain", "dortmund"]}

    h = morlet_kernel(FS, F0, omega0=OMEGA)
    Lv = T - len(h) + 1  # 805 samples (16.1 cycles at 10 Hz!)
    k = np.rint(CYC * FS / F0).astype(int)
    ok = k < Lv
    k_grid = k[ok]
    cyc_grid = CYC[ok]  # 0.0 .. 16.0 cycles (161 lags)
    denom_v = (Lv - k_grid).astype(float)

    nfft_conv = next_fast_len(T + len(h) - 1)
    H_conv = fft(h, n=nfft_conv)
    nfft_ac = next_fast_len(2 * Lv)
    H_T = np.fft.fft(h, n=T)
    nf = T // 2 + 1
    H2 = np.abs(H_T[:nf]) ** 2

    # Evaluate 3 Myrov metrics: (1) Plateau-trimmed lifetime (Myrov public code), (2) Full-sum CDF lifetime, (3) Integral AUC (sum of C1 over 0.5-16 cycles)
    metrics_store = {
        mtype: {ds: {n: {c: np.empty((len(valid_subs[ds]), 2)) for c in ["P", "Y", "M", "N", "E"]}
                     for n in NVALS_TEST} for ds in ["tdbrain", "dortmund"]}
        for mtype in ["1_Myrov_Plateau_Lifetime", "2_FullSum_CDF_Lifetime", "3_Curve_AUC_0.5_16cyc"]
    }
    ml_auc = cyc_grid >= 0.5

    t0 = time.time()
    for ds in ["tdbrain", "dortmund"]:
        cache_dir = os.path.join(RES_PROJ, f"cache_{ds}")
        sub_idx = {s: i for i, s in enumerate(valid_subs[ds])}
        for fn in sorted(os.listdir(cache_dir)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(os.path.join(cache_dir, fn), allow_pickle=True)
            sub = str(z["subject"])
            if sub not in sub_idx:
                continue
            si = sub_idx[sub]
            d = z["data"].astype(float)
            A, B_rev = d[:12], d[-12:][::-1]
            AB = np.concatenate([A, B_rev], axis=0)

            Xf = fft(AB, n=nfft_conv, axis=-1)
            Z = ifft(Xf * H_conv[None, None, :], axis=-1)[:, :, len(h) - 1:len(h) - 1 + Lv]
            mag = np.abs(Z)
            u = np.where(mag > 1e-15, Z / np.maximum(mag, 1e-15), 0.0)
            Fu = fft(u, n=nfft_ac, axis=-1)
            ac_u = ifft(Fu * np.conj(Fu), axis=-1)[:, :, k_grid]
            acA_cum = np.cumsum(ac_u[:12], axis=0)
            acB_cum = np.cumsum(ac_u[12:], axis=0)

            XA = rfft(A, axis=-1)
            W_sp = (np.abs(XA) ** 2) * H2[None, None, :]
            G = np.zeros((12, 2, T), dtype=complex)
            G[:, :, :nf] = W_sp
            ac_s = np.fft.ifft(G, axis=-1)
            E_pow = np.real(ac_s[:, :, 0])
            rho = ac_s[:, :, k_grid] / np.maximum(E_pow[:, :, None], 1e-30)
            Phi_ep = phi_complex(rho)

            for n in NVALS_TEST:
                cP = np.abs(acA_cum[n - 1] / (float(n) * denom_v[None, :]))
                cY = np.abs(acB_cum[n - 1] / (float(n) * denom_v[None, :]))
                w_e = E_pow[:n] / np.sum(E_pow[:n], axis=0, keepdims=True)
                cM = gaussian_C1(np.abs(np.sum(w_e[:, :, None] * rho[:n], axis=0)))
                cN = gaussian_C1(np.abs(np.mean(rho[:n], axis=0)))
                cE = np.abs(np.mean(Phi_ep[:n], axis=0))

                for ch in [0, 1]:
                    for col, curv in [("P", cP[ch]), ("Y", cY[ch]), ("M", cM[ch]), ("N", cN[ch]), ("E", cE[ch])]:
                        lp, _ = lifetime_from_curve(curv, cyc_grid, method="myrov")
                        lf, _ = lifetime_from_curve(curv, cyc_grid, method="paper")
                        auc = float(np.mean(curv[ml_auc]))
                        metrics_store["1_Myrov_Plateau_Lifetime"][ds][n][col][si, ch] = lp
                        metrics_store["2_FullSum_CDF_Lifetime"][ds][n][col][si, ch] = lf
                        metrics_store["3_Curve_AUC_0.5_16cyc"][ds][n][col][si, ch] = auc
        print(f"computed Myrov lifetimes for {ds} ({time.time()-t0:.1f}s)", flush=True)

    all_rows = []
    for mi, (mtype, dd) in enumerate(metrics_store.items()):
        rlist = eval_boot(dd, B=B, seed=20263900 + mi)
        for r in rlist:
            r["target_metric"] = mtype
            all_rows.append(r)
    df = pd.DataFrame(all_rows)
    for out_dir in dict.fromkeys([RES_V13, RES_PROJ]):
        df.to_csv(os.path.join(out_dir, "V39_MYROV_LIFETIME_AVERAGING.csv"), index=False)

    print("\n=== MYROV LIFETIME & FULL-CURVE AUC RESULTS (48 s, %) ===", flush=True)
    sub = df[(df.duration_s == 48) & (df.metric.isin(["G_P_to_E", "G_P_to_N", "G_M", "G_N", "G_E", "Delta_M_N", "Delta_M_E", "G_M_to_E"]))].copy()
    sub["str"] = sub.apply(lambda r: f"{100*r.point:+.2f} [{100*r.ci_lo:+.2f},{100*r.ci_hi:+.2f}]", axis=1)
    piv = sub.pivot(index="target_metric", columns="metric", values="str")[["G_P_to_E", "G_M", "G_N", "G_E", "Delta_M_N", "Delta_M_E", "G_M_to_E"]]
    print(piv.to_string(), flush=True)
    print("Saved V39 canonical CSV.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    main(B=args.B)
