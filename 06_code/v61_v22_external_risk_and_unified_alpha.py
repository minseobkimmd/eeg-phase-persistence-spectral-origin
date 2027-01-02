# -*- coding: utf-8 -*-
"""v61 Exact External Out-of-Cohort Prediction Risk Decomposition & Unified seed=42 Alpha-Path Bootstrap (v22).

Part A: Verifies and computes the exact out-of-cohort external prediction risk identity:
    R_M - R_{MP} = 2 * beta_P * E_te[(Y - Yhat_M)(-D^perp_tr)]
                 + 2 * beta_P * E_te[(Y - Yhat_M)(eps^perp_tr)]
                 - beta_P^2 * E_te[(P^perp_tr)^2]
where M = A_M, N = A_N, D = M - N, P = N + eps (and also E = A_E cross-check),
using the exact unified 5,000-draw paired both-cohort bootstrap (seed = 42).

Part B: Recomputes the 10-point continuous normalization path alpha in [-1, 2]
using the exact same unified 5,000-draw seed = 42 bootstrap indices as Table 1
so Table S3e (alpha = 0 and alpha = 1) matches Table 1 identically to 2 decimal places.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.fft import rfft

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

DURS = [4, 8, 16, 32, 48]
ALPHAS = [-1.0, -0.5, 0.0, 0.25, 0.50, 0.75, 1.0, 1.25, 1.5, 2.0]
B_BOOT = 5000
SEED = 42
T = 2000
F0 = 10.0
OMEGA = 7.5


def save_csv(df, name):
    for d in dict.fromkeys([RES_V13, RES_PROJ]):
        df.to_csv(os.path.join(d, name), index=False)
    print(f"Saved {name} ({len(df)} rows)", flush=True)


def pivot_by_dur(df, ds, cols):
    sub_df = df[df.dataset == ds]
    subs = sorted(sub_df["subject"].astype(str).unique())
    out = {}
    for dur in DURS:
        dsub = sub_df[sub_df.duration_s == dur]
        arrs = {}
        for c in cols:
            piv = dsub.pivot(index="subject", columns="channel", values=c).loc[subs, ["O1", "O2"]].to_numpy(dtype=float)
            arrs[c] = piv
        out[dur] = arrs
    return subs, out


def external_risk_decomp_dir(tr, te, ref_key="A_N"):
    """Exact external MSE reduction decomposition for one (train -> test) direction.

    Returns dict of raw MSE terms (2-ch average) and percentage-of-R_M terms:
      t1_agg:  2 * beta_P * E_te[(Y - Yhat_M)(-D^perp_tr)] / R_M
      t2_eps:  2 * beta_P * E_te[(Y - Yhat_M)(eps^perp_tr)] / R_M
      t3_pen: -beta_P^2 * E_te[(P^perp_tr)^2] / R_M  (negative contribution, or report +penalty)
      G_M:     (R_M - R_MP) / R_M = t1_agg + t2_eps - t3_pen_pos
    """
    Mtr, Ntr, Ptr, Ytr = tr["A_M"], tr[ref_key], tr["P_n"], tr["Y_n"]
    Mte, Nte, Pte, Yte = te["A_M"], te[ref_key], te["P_n"], te["Y_n"]
    Dtr, Dte = Mtr - Ntr, Mte - Nte
    Etr, Ete = Ptr - Ntr, Pte - Nte

    n_tr, n_te = len(Ytr), len(Yte)
    R_M = 0.0
    R_MP = 0.0
    T1 = 0.0
    T2 = 0.0
    T3_pen = 0.0
    max_fwl_err = 0.0
    max_lin_err = 0.0

    for ch in range(2):
        Xm_tr = np.column_stack([np.ones(n_tr), Mtr[:, ch]])
        Xm_te = np.column_stack([np.ones(n_te), Mte[:, ch]])
        Xmp_tr = np.column_stack([np.ones(n_tr), Mtr[:, ch], Ptr[:, ch]])
        Xmp_te = np.column_stack([np.ones(n_te), Mte[:, ch], Pte[:, ch]])

        # Frozen training fits
        a_m = np.linalg.lstsq(Xm_tr, Ytr[:, ch], rcond=None)[0]
        a_mp = np.linalg.lstsq(Xmp_tr, Ytr[:, ch], rcond=None)[0]
        beta_P = a_mp[2]

        c_P = np.linalg.lstsq(Xm_tr, Ptr[:, ch], rcond=None)[0]
        c_D = np.linalg.lstsq(Xm_tr, Dtr[:, ch], rcond=None)[0]
        c_E = np.linalg.lstsq(Xm_tr, Etr[:, ch], rcond=None)[0]

        yhat_M = Xm_te @ a_m
        yhat_MP = Xmp_te @ a_mp
        res_M = Yte[:, ch] - yhat_M

        P_perp = Pte[:, ch] - Xm_te @ c_P
        D_perp = Dte[:, ch] - Xm_te @ c_D
        E_perp = Ete[:, ch] - Xm_te @ c_E

        max_lin_err = max(max_lin_err, float(np.max(np.abs(P_perp - (-D_perp + E_perp)))))
        max_fwl_err = max(max_fwl_err, float(np.max(np.abs(yhat_MP - (yhat_M + beta_P * P_perp)))))

        R_M += 0.5 * float(np.mean(res_M ** 2))
        R_MP += 0.5 * float(np.mean((Yte[:, ch] - yhat_MP) ** 2))
        T1 += 0.5 * float(np.mean(2.0 * beta_P * res_M * (-D_perp)))
        T2 += 0.5 * float(np.mean(2.0 * beta_P * res_M * E_perp))
        T3_pen += 0.5 * float(np.mean((beta_P ** 2) * (P_perp ** 2)))

    id_err = abs((R_M - R_MP) - (T1 + T2 - T3_pen))
    return dict(
        R_M=R_M, R_MP=R_MP, dR=R_M - R_MP,
        T1_raw=T1, T2_raw=T2, T3_pen_raw=T3_pen,
        G_M_pct=100.0 * (R_M - R_MP) / R_M,
        T1_pct=100.0 * T1 / R_M,
        T2_pct=100.0 * T2 / R_M,
        T3_pen_pct=100.0 * T3_pen / R_M,
        T1_plus_T2_pct=100.0 * (T1 + T2) / R_M,
        T1_share_of_signal=100.0 * T1 / (T1 + T2) if abs(T1 + T2) > 1e-12 else np.nan,
        max_lin_err=max_lin_err, max_fwl_err=max_fwl_err, id_err=id_err,
    )


def compute_alpha_arrays(td_subs, do_subs):
    """Compute 48-s A_alpha (N, 2) for 10 alphas directly from cached split-A 12 epochs."""
    h = morlet_kernel(FS, F0, omega0=OMEGA)
    H = np.fft.fft(h, n=T)
    nf = T // 2 + 1
    H2 = np.abs(H[:nf]) ** 2
    Lv = T - len(h) + 1
    k = np.rint(CYCLES_COMMON * FS / F0).astype(int)
    k = k[k < Lv]
    ML = (CYCLES_COMMON[:len(k)] >= 0.5) & (CYCLES_COMMON[:len(k)] <= 5.0)
    k_ml = k[ML]

    out = {}
    for ds, subs in [("tdbrain", td_subs), ("dortmund", do_subs)]:
        cdir = os.path.join(RES_PROJ, f"cache_{ds}")
        smap = {}
        for fn in sorted(os.listdir(cdir)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(os.path.join(cdir, fn), allow_pickle=True)
            s = str(z["subject"])
            if s in set(subs):
                smap[s] = z["data"][:12].astype(float)  # (12, 2, T)

        N = len(subs)
        E_A = np.empty((N, 12, 2))
        rho_A = np.empty((N, 12, 2, len(k_ml)), dtype=complex)
        for si, s in enumerate(subs):
            X = rfft(smap[s], axis=-1)
            W = (np.abs(X) ** 2) * H2[None, None, :]
            G = np.zeros((12, 2, T), dtype=complex)
            G[:, :, :nf] = W
            ac = np.fft.ifft(G, axis=-1)
            E_pow = np.maximum(np.real(ac[:, :, 0]), 1e-30)
            E_A[si] = E_pow
            rho_A[si] = ac[:, :, k_ml] / E_pow[:, :, None]

        arrs = {}
        for a in ALPHAS:
            lw = (1.0 - a) * np.log(E_A)
            lw = lw - lw.max(axis=1, keepdims=True)
            w = np.exp(lw)
            w = w / w.sum(axis=1, keepdims=True)
            rho_a = np.sum(w[:, :, :, None] * rho_A, axis=1)
            arrs[a] = gaussian_C1(np.abs(rho_a)).mean(axis=-1)
        out[ds] = arrs
    return out


def eval_alpha_dir(Ptr, Ytr, Atr, Pte, Yte, Ate):
    n_tr, n_te = len(Ytr), len(Yte)
    seP = seA = seAP = 0.0
    for ch in range(2):
        Xp_tr = np.column_stack([np.ones(n_tr), Ptr[:, ch]])
        Xp_te = np.column_stack([np.ones(n_te), Pte[:, ch]])
        cP = np.linalg.lstsq(Xp_tr, Ytr[:, ch], rcond=None)[0]
        seP += np.mean((Yte[:, ch] - Xp_te @ cP) ** 2)

        Xa_tr = np.column_stack([np.ones(n_tr), Atr[:, ch]])
        Xa_te = np.column_stack([np.ones(n_te), Ate[:, ch]])
        cA = np.linalg.lstsq(Xa_tr, Ytr[:, ch], rcond=None)[0]
        seA += np.mean((Yte[:, ch] - Xa_te @ cA) ** 2)

        Xap_tr = np.column_stack([np.ones(n_tr), Atr[:, ch], Ptr[:, ch]])
        Xap_te = np.column_stack([np.ones(n_te), Ate[:, ch], Pte[:, ch]])
        cAP = np.linalg.lstsq(Xap_tr, Ytr[:, ch], rcond=None)[0]
        seAP += np.mean((Yte[:, ch] - Xap_te @ cAP) ** 2)
    return 100.0 * (1.0 - seAP / seA), 100.0 * (1.0 - seA / seP)


def main():
    t0 = time.time()
    df = pd.read_csv(os.path.join(RES_V13, "V36_SHAPLEY_RAW.csv"))
    cols = ["P_n", "Y_n", "A_M", "A_N", "A_E"]
    td_subs, td_data = pivot_by_dur(df, "tdbrain", cols)
    do_subs, do_data = pivot_by_dur(df, "dortmund", cols)
    n_td, n_do = len(td_subs), len(do_subs)
    print(f"Loaded V36_SHAPLEY_RAW: TDBRAIN n={n_td}, Dortmund n={n_do}", flush=True)

    # Compute 48-s alpha arrays and verify exact parity with A_M and A_N
    alpha_arrs = compute_alpha_arrays(td_subs, do_subs)
    err_M_td = np.max(np.abs(alpha_arrs["tdbrain"][0.0] - td_data[48]["A_M"]))
    err_N_td = np.max(np.abs(alpha_arrs["tdbrain"][1.0] - td_data[48]["A_N"]))
    err_M_do = np.max(np.abs(alpha_arrs["dortmund"][0.0] - do_data[48]["A_M"]))
    err_N_do = np.max(np.abs(alpha_arrs["dortmund"][1.0] - do_data[48]["A_N"]))
    print(f"Alpha-path parity check: max|A(0)-A_M|={max(err_M_td, err_M_do):.2e}, "
          f"max|A(1)-A_N|={max(err_N_td, err_N_do):.2e}", flush=True)

    # --- Point estimates for Part A (External Risk Decomposition) ---
    pt_ext = {}
    for ref_key in ["A_N", "A_E"]:
        pt_ext[ref_key] = {}
        for dur in DURS:
            d1 = external_risk_decomp_dir(td_data[dur], do_data[dur], ref_key)
            d2 = external_risk_decomp_dir(do_data[dur], td_data[dur], ref_key)
            avg = {k: 0.5 * (d1[k] + d2[k]) for k in ["G_M_pct", "T1_pct", "T2_pct", "T3_pen_pct", "T1_plus_T2_pct", "dR", "T1_raw", "T2_raw", "T3_pen_raw", "R_M"]}
            avg["T1_share_of_signal"] = 100.0 * avg["T1_pct"] / avg["T1_plus_T2_pct"] if abs(avg["T1_plus_T2_pct"]) > 1e-12 else np.nan
            pt_ext[ref_key][dur] = dict(TD2DO=d1, DO2TD=d2, AVG=avg)
            if dur == 48:
                print(f"\n[48 s External Risk Decomposition, ref={ref_key}]")
                print(f"  Max linearity err: {max(d1['max_lin_err'], d2['max_lin_err']):.2e}, "
                      f"FWL err: {max(d1['max_fwl_err'], d2['max_fwl_err']):.2e}, "
                      f"Risk identity err: {max(d1['id_err'], d2['id_err']):.2e}")
                for lbl, dd in [("TD->DO", d1), ("DO->TD", d2), ("Avg", avg)]:
                    print(f"  {lbl:6s}: G_M={dd['G_M_pct']:+.2f}%  =  Term1(agg) {dd['T1_pct']:+.2f}%  +  Term2(eps) {dd['T2_pct']:+.2f}%  -  Term3(pen) {dd['T3_pen_pct']:.2f}%")

    # --- Point estimates for Part B (Unified alpha-path) ---
    pt_a_gp = np.empty(len(ALPHAS))
    pt_a_g2 = np.empty(len(ALPHAS))
    for ai, a in enumerate(ALPHAS):
        gp1, g21 = eval_alpha_dir(td_data[48]["P_n"], td_data[48]["Y_n"], alpha_arrs["tdbrain"][a],
                                  do_data[48]["P_n"], do_data[48]["Y_n"], alpha_arrs["dortmund"][a])
        gp2, g22 = eval_alpha_dir(do_data[48]["P_n"], do_data[48]["Y_n"], alpha_arrs["dortmund"][a],
                                  td_data[48]["P_n"], td_data[48]["Y_n"], alpha_arrs["tdbrain"][a])
        pt_a_gp[ai] = 0.5 * (gp1 + gp2)
        pt_a_g2[ai] = 0.5 * (g21 + g22)

    # --- Unified 5,000-draw paired bootstrap (EXACT seed = 42 index stream as v45!) ---
    rng = np.random.default_rng(SEED)
    ext_keys = ["G_M_pct", "T1_pct", "T2_pct", "T3_pen_pct", "T1_plus_T2_pct"]
    boot_ext_48 = {ref: {dir_: {k: np.empty(B_BOOT) for k in ext_keys} for dir_ in ["TD2DO", "DO2TD", "AVG"]} for ref in ["A_N", "A_E"]}
    boot_ext_pool = {ref: {k: np.empty(B_BOOT) for k in ext_keys} for ref in ["A_N", "A_E"]}
    boot_a_gp = np.empty((B_BOOT, len(ALPHAS)))
    boot_a_g2 = np.empty((B_BOOT, len(ALPHAS)))
    boot_argmin = np.empty(B_BOOT)
    boot_argmax = np.empty(B_BOOT)

    print(f"\nRunning unified {B_BOOT}-draw bootstrap (exact seed={SEED} indices)...", flush=True)
    for b in range(B_BOOT):
        idx_td = rng.integers(0, n_td, size=n_td)
        idx_do = rng.integers(0, n_do, size=n_do)

        # Part A: 48s & pooled across 5 durations (ref = A_N, A_E)
        for ref in ["A_N", "A_E"]:
            pool_acc = {k: 0.0 for k in ext_keys}
            for dur in DURS:
                tr_td = {c: td_data[dur][c][idx_td] for c in cols}
                tr_do = {c: do_data[dur][c][idx_do] for c in cols}
                d1 = external_risk_decomp_dir(tr_td, tr_do, ref)
                d2 = external_risk_decomp_dir(tr_do, tr_td, ref)
                for k in ext_keys:
                    av = 0.5 * (d1[k] + d2[k])
                    pool_acc[k] += av / len(DURS)
                    if dur == 48:
                        boot_ext_48[ref]["TD2DO"][k][b] = d1[k]
                        boot_ext_48[ref]["DO2TD"][k][b] = d2[k]
                        boot_ext_48[ref]["AVG"][k][b] = av
            for k in ext_keys:
                boot_ext_pool[ref][k][b] = pool_acc[k]

        # Part B: 48-s alpha path
        Ptr_td, Ytr_td = td_data[48]["P_n"][idx_td], td_data[48]["Y_n"][idx_td]
        Ptr_do, Ytr_do = do_data[48]["P_n"][idx_do], do_data[48]["Y_n"][idx_do]
        for ai, a in enumerate(ALPHAS):
            Atr_td = alpha_arrs["tdbrain"][a][idx_td]
            Atr_do = alpha_arrs["dortmund"][a][idx_do]
            gp1, g21 = eval_alpha_dir(Ptr_td, Ytr_td, Atr_td, Ptr_do, Ytr_do, Atr_do)
            gp2, g22 = eval_alpha_dir(Ptr_do, Ytr_do, Atr_do, Ptr_td, Ytr_td, Atr_td)
            boot_a_gp[b, ai] = 0.5 * (gp1 + gp2)
            boot_a_g2[b, ai] = 0.5 * (g21 + g22)
        boot_argmin[b] = ALPHAS[int(np.argmin(boot_a_gp[b]))]
        boot_argmax[b] = ALPHAS[int(np.argmax(boot_a_g2[b]))]

        if (b + 1) % 1000 == 0:
            print(f"  completed {b + 1}/{B_BOOT} draws ({time.time() - t0:.1f}s)", flush=True)

    # Save Part A CSV
    ext_rows = []
    for ref in ["A_N", "A_E"]:
        for dir_ in ["TD2DO", "DO2TD", "AVG"]:
            for k in ext_keys:
                pt = pt_ext[ref][48][dir_][k]
                arr = boot_ext_48[ref][dir_][k]
                lo, hi = np.percentile(arr, [2.5, 97.5])
                ext_rows.append(dict(ref=ref, scope="dur_48s", direction=dir_, metric=k,
                                     point_pct=pt, ci_lo_pct=lo, ci_hi_pct=hi,
                                     raw_mse_1e4=1e4 * pt_ext[ref][48][dir_].get(
                                         {"G_M_pct": "dR", "T1_pct": "T1_raw", "T2_pct": "T2_raw", "T3_pen_pct": "T3_pen_raw"}.get(k, "R_M"), np.nan
                                     ) if k != "T1_plus_T2_pct" else np.nan))
        for k in ext_keys:
            pt = float(np.mean([pt_ext[ref][d]["AVG"][k] for d in DURS]))
            arr = boot_ext_pool[ref][k]
            lo, hi = np.percentile(arr, [2.5, 97.5])
            ext_rows.append(dict(ref=ref, scope="pooled_all", direction="AVG", metric=k,
                                 point_pct=pt, ci_lo_pct=lo, ci_hi_pct=hi, raw_mse_1e4=np.nan))
    df_ext = pd.DataFrame(ext_rows)
    save_csv(df_ext, "V61_EXTERNAL_RISK_DECOMP.csv")

    print("\n=== SUMMARY: 48-s Exact External Risk Decomposition (ref = A_N, % of R_M) ===")
    sub_n = df_ext[(df_ext.ref == "A_N") & (df_ext.scope == "dur_48s")]
    for _, r in sub_n.iterrows():
        print(f"  {r['direction']:5s} {r['metric']:14s}: {r['point_pct']:+6.2f}% [{r['ci_lo_pct']:+6.2f}, {r['ci_hi_pct']:+6.2f}]")

    # Save Part B CSV (Unified seed=42 alpha-path)
    a_rows = []
    amin_lo, amin_hi = np.percentile(boot_argmin, [2.5, 97.5])
    amax_lo, amax_hi = np.percentile(boot_argmax, [2.5, 97.5])
    for ai, a in enumerate(ALPHAS):
        gp_lo, gp_hi = np.percentile(boot_a_gp[:, ai], [2.5, 97.5])
        g2_lo, g2_hi = np.percentile(boot_a_g2[:, ai], [2.5, 97.5])
        a_rows.append(dict(
            alpha=a,
            G_phase_pct=pt_a_gp[ai], G_phase_lo_pct=gp_lo, G_phase_hi_pct=gp_hi,
            G_P_to_A_pct=pt_a_g2[ai], G_P_to_A_lo_pct=g2_lo, G_P_to_A_hi_pct=g2_hi,
            argmin_ci_lo=amin_lo, argmin_ci_hi=amin_hi,
            argmax_ci_lo=amax_lo, argmax_ci_hi=amax_hi,
        ))
    df_a = pd.DataFrame(a_rows)
    save_csv(df_a, "V61_UNIFIED_ALPHA_PATH.csv")

    print("\n=== SUMMARY: Unified seed=42 Alpha-Path (48 s, matches Table 1 at alpha=0,1!) ===")
    for _, r in df_a.iterrows():
        print(f"  alpha={r['alpha']:+5.2f}: G_phase={r['G_phase_pct']:+6.2f}% [{r['G_phase_lo_pct']:+6.2f}, {r['G_phase_hi_pct']:+6.2f}]  |  "
              f"G_P->A={r['G_P_to_A_pct']:+6.2f}% [{r['G_P_to_A_lo_pct']:+6.2f}, {r['G_P_to_A_hi_pct']:+6.2f}]")
    print(f"  argmin G(alpha) 95% CI: [{amin_lo:.2f}, {amin_hi:.2f}]; argmax G_P->A 95% CI: [{amax_lo:.2f}, {amax_hi:.2f}]")
    print(f"\nDONE in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
