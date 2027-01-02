"""
v80_v30_final_surgical_audits.py
--------------------------------
Surgical v30 statistical audits (zero EEG reprocessing; exact unified B=5,000, seed=42 bootstrap
matching Main Tables 1-2 and Table S3g):
  1. Direct paired spectral replacement tests D_replace:
       D_replace(AE) = 100 * (R_{AM+AE} / R_{AM+P} - 1)
       D_replace(AN) = 100 * (R_{AM+AN} / R_{AM+P} - 1)
     plus direct Relative-MSE difference (R_{AM+X} - R_{AM+P}) and redundancy ratio
     across 48 s (bidirectional mean + both directions) and pooled 4-48 s, with
     two-sided 95% CI and one-sided 95% upper bound (no post-hoc non-inferiority margin).
  2. Complete uncalibrated prediction audit (MSE, uncalibrated MSE reduction vs. direct P,
     and uncalibrated bias/variance) across 4 s, 8 s, 16 s, 32 s, 48 s (both cohorts + mean)
     and pooled 4-48 s with 5,000-draw paired bootstrap 95% CIs (for Supplementary Table S1d).
Outputs:
  - 04_results/V80_D_REPLACE_PAIRED.csv
  - 04_results/V80_UNCALIBRATED_AUDIT.csv
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "04_results")
DURS = [4, 8, 16, 32, 48]


def fit_ols2ch(Xtr_list, ytr, Xte_list, yte):
    n_tr, n_te = ytr.shape[0], yte.shape[0]
    k = len(Xtr_list) + 1
    mse_ch = 0.0
    for ch in range(2):
        A = np.empty((n_tr, k), dtype=float)
        A[:, 0] = 1.0
        for j, arr in enumerate(Xtr_list):
            A[:, j + 1] = arr[:, ch]
        b = ytr[:, ch]
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
        Ate = np.empty((n_te, k), dtype=float)
        Ate[:, 0] = 1.0
        for j, arr in enumerate(Xte_list):
            Ate[:, j + 1] = arr[:, ch]
        pred = Ate @ coef
        mse_ch += np.mean((yte[:, ch] - pred) ** 2)
    return 0.5 * mse_ch


def uncal_mse2ch(pred, y):
    return 0.5 * (np.mean((y[:, 0] - pred[:, 0]) ** 2) + np.mean((y[:, 1] - pred[:, 1]) ** 2))


def uncal_bias2ch(pred, y):
    return 0.5 * (np.mean(pred[:, 0] - y[:, 0]) + np.mean(pred[:, 1] - y[:, 1]))


def main():
    df = pd.read_csv(os.path.join(RES, "V36_SHAPLEY_RAW.csv"))
    td_subs = sorted(df[df.dataset == "tdbrain"]["subject"].astype(str).unique())
    do_subs = sorted(df[df.dataset == "dortmund"]["subject"].astype(str).unique())
    n_td, n_do = len(td_subs), len(do_subs)

    cols = ["P_n", "Y_n", "A_M", "A_N", "A_E"]

    def get_d(ds, subs):
        sub_df = df[df.dataset == ds]
        out = {}
        for dur in DURS:
            dsub = sub_df[sub_df.duration_s == dur]
            out[dur] = {
                c: dsub.pivot(index="subject", columns="channel", values=c).loc[subs, ["O1", "O2"]].to_numpy(dtype=float)
                for c in cols
            }
        return out

    td_d = get_d("tdbrain", td_subs)
    do_d = get_d("dortmund", do_subs)

    # Check if S_19 exists in V19_DURATION_GRID_RAW.csv or ANALYTIC_DURATION_RAW.csv
    s19_loaded = False
    for fn in ["ANALYTIC_DURATION_RAW.csv", "V19_DURATION_GRID_RAW.csv"]:
        p = os.path.join(RES, fn)
        if os.path.exists(p):
            df_s = pd.read_csv(p)
            scol = [c for c in df_s.columns if c.lower() in ("s_19", "s19", "s_mean", "mc_mean", "s_n", "s_mc")]
            if scol:
                sc = scol[0]
                dcol = "duration_s" if "duration_s" in df_s.columns else "duration"
                for ds, subs, target in [("tdbrain", td_subs, td_d), ("dortmund", do_subs, do_d)]:
                    sub_s = df_s[df_s.dataset == ds]
                    for dur in DURS:
                        dsub = sub_s[sub_s[dcol] == dur]
                        if len(dsub) > 0:
                            target[dur]["S_19"] = dsub.pivot(index="subject", columns="channel", values=sc).loc[subs, ["O1", "O2"]].to_numpy(dtype=float)
                s19_loaded = True
                print(f"Loaded S_19 column '{sc}' from {fn}", flush=True)
                break

    def eval_replace(td_x, do_x):
        def one(t1, t2):
            mP = fit_ols2ch([t1["P_n"]], t1["Y_n"], [t2["P_n"]], t2["Y_n"])
            mM = fit_ols2ch([t1["A_M"]], t1["Y_n"], [t2["A_M"]], t2["Y_n"])
            mMP = fit_ols2ch([t1["A_M"], t1["P_n"]], t1["Y_n"], [t2["A_M"], t2["P_n"]], t2["Y_n"])
            mME = fit_ols2ch([t1["A_M"], t1["A_E"]], t1["Y_n"], [t2["A_M"], t2["A_E"]], t2["Y_n"])
            mMN = fit_ols2ch([t1["A_M"], t1["A_N"]], t1["Y_n"], [t2["A_M"], t2["A_N"]], t2["Y_n"])
            mMEP = fit_ols2ch([t1["A_M"], t1["A_E"], t1["P_n"]], t1["Y_n"], [t2["A_M"], t2["A_E"], t2["P_n"]], t2["Y_n"])
            return dict(
                mP=mP, mM=mM, mMP=mMP, mME=mME, mMN=mMN, mMEP=mMEP,
                rel_M=100.0 * mM / mP,
                rel_MP=100.0 * mMP / mP,
                rel_ME=100.0 * mME / mP,
                rel_MN=100.0 * mMN / mP,
                rel_MEP=100.0 * mMEP / mP,
                D_rep_AE=100.0 * (mME / mMP - 1.0),
                D_rep_AN=100.0 * (mMN / mMP - 1.0),
                dRel_AE=100.0 * (mME - mMP) / mP,
                dRel_AN=100.0 * (mMN - mMP) / mP,
                red_AE=100.0 * (1.0 - (mME - mMEP) / max(mM - mMP, 1e-15)),
            )

        out = {}
        for dur in DURS:
            r1 = one(td_x[dur], do_x[dur])  # TD -> DO
            r2 = one(do_x[dur], td_x[dur])  # DO -> TD
            out[(dur, "TD->DO")] = r1
            out[(dur, "DO->TD")] = r2
            # Bidirectional mean (matching Table 2 convention: mean of directional ratios/rel MSE)
            avg = {k: 0.5 * (r1[k] + r2[k]) for k in r1}
            # Also compute exact ratio of bidirectional-mean rel_ME / rel_MP
            avg["D_rep_AE_ratio_of_means"] = 100.0 * (avg["rel_ME"] / avg["rel_MP"] - 1.0)
            avg["D_rep_AN_ratio_of_means"] = 100.0 * (avg["rel_MN"] / avg["rel_MP"] - 1.0)
            out[(dur, "Mean")] = avg
        # Pooled 4-48 s across all 10 conditions
        pool = {}
        for k in out[(48, "Mean")]:
            pool[k] = float(np.mean([out[(d, "Mean")][k] for d in DURS]))
        out[("Pooled", "Mean")] = pool
        return out

    def eval_uncal(td_x, do_x):
        out = {}
        for dur in DURS:
            for ds_name, x in [("TDBRAIN", td_x[dur]), ("Dortmund", do_x[dur])]:
                uP = uncal_mse2ch(x["P_n"], x["Y_n"])
                uM = uncal_mse2ch(x["A_M"], x["Y_n"])
                uN = uncal_mse2ch(x["A_N"], x["Y_n"])
                uE = uncal_mse2ch(x["A_E"], x["Y_n"])
                row = dict(
                    mse_P=uP, mse_M=uM, mse_N=uN, mse_E=uE,
                    G_uncal_M=100.0 * (1.0 - uM / uP),
                    G_uncal_N=100.0 * (1.0 - uN / uP),
                    G_uncal_E=100.0 * (1.0 - uE / uP),
                    bias_P=uncal_bias2ch(x["P_n"], x["Y_n"]),
                    bias_M=uncal_bias2ch(x["A_M"], x["Y_n"]),
                    bias_N=uncal_bias2ch(x["A_N"], x["Y_n"]),
                    bias_E=uncal_bias2ch(x["A_E"], x["Y_n"]),
                )
                if s19_loaded:
                    uS = uncal_mse2ch(x["S_19"], x["Y_n"])
                    row["mse_S19"] = uS
                    row["G_uncal_S19"] = 100.0 * (1.0 - uS / uP)
                    row["bias_S19"] = uncal_bias2ch(x["S_19"], x["Y_n"])
                out[(dur, ds_name)] = row
            out[(dur, "Mean")] = {
                k: 0.5 * (out[(dur, "TDBRAIN")][k] + out[(dur, "Dortmund")][k])
                for k in out[(dur, "TDBRAIN")]
            }
        out[("Pooled", "Mean")] = {
            k: float(np.mean([out[(d, "Mean")][k] for d in DURS]))
            for k in out[(48, "Mean")]
        }
        return out

    pt_rep = eval_replace(td_d, do_d)
    pt_unc = eval_uncal(td_d, do_d)

    # Exact unified 5,000-draw paired both-cohort bootstrap (seed=42, identical to v45 & v78)
    B = 5000
    rng = np.random.default_rng(42)
    rep_keys = [(48, "TD->DO"), (48, "DO->TD"), (48, "Mean"), ("Pooled", "Mean")]
    unc_keys = [(4, "Mean"), (16, "Mean"), (48, "TDBRAIN"), (48, "Dortmund"), (48, "Mean"), ("Pooled", "Mean")]
    rep_metrics = ["rel_MP", "rel_ME", "rel_MN", "D_rep_AE", "D_rep_AN", "D_rep_AE_ratio_of_means", "D_rep_AN_ratio_of_means", "dRel_AE", "dRel_AN"]
    unc_metrics = list(pt_unc[(48, "Mean")].keys())

    boot_rep = {(k, m): np.empty(B, dtype=float) for k in rep_keys for m in rep_metrics}
    boot_unc = {(k, m): np.empty(B, dtype=float) for k in unc_keys for m in unc_metrics}

    cols_all = list(td_d[48].keys())
    for b in range(B):
        idx_td = rng.integers(0, n_td, size=n_td)
        idx_do = rng.integers(0, n_do, size=n_do)
        td_b = {dur: {c: td_d[dur][c][idx_td] for c in cols_all} for dur in DURS}
        do_b = {dur: {c: do_d[dur][c][idx_do] for c in cols_all} for dur in DURS}
        rr = eval_replace(td_b, do_b)
        uu = eval_uncal(td_b, do_b)
        for k in rep_keys:
            for m in rep_metrics:
                if m in rr[k]:
                    boot_rep[(k, m)][b] = rr[k][m]
        for k in unc_keys:
            for m in unc_metrics:
                boot_unc[(k, m)][b] = uu[k][m]
        if (b + 1) % 1000 == 0:
            print(f"  bootstrap {b + 1}/{B} done", flush=True)

    # Save V80_D_REPLACE_PAIRED.csv
    rows_rep = []
    for k in rep_keys:
        dur_lbl, dir_lbl = k
        for m in rep_metrics:
            if m not in pt_rep[k]:
                continue
            arr = boot_rep[(k, m)]
            rows_rep.append(dict(
                scope=str(dur_lbl),
                direction=dir_lbl,
                metric=m,
                point=float(pt_rep[k][m]),
                ci_lo=float(np.percentile(arr, 2.5)),
                ci_hi=float(np.percentile(arr, 97.5)),
                ub95=float(np.percentile(arr, 95.0)),
                boot_mean=float(np.mean(arr)),
                boot_sd=float(np.std(arr, ddof=1)),
                pr_gt0=float(np.mean(arr > 0)),
            ))
    df_rep = pd.DataFrame(rows_rep)
    df_rep.to_csv(os.path.join(RES, "V80_D_REPLACE_PAIRED.csv"), index=False)

    # Save V80_UNCALIBRATED_AUDIT.csv
    rows_unc = []
    for k in unc_keys:
        dur_lbl, dir_lbl = k
        for m in unc_metrics:
            arr = boot_unc[(k, m)]
            rows_unc.append(dict(
                scope=str(dur_lbl),
                cohort=dir_lbl,
                metric=m,
                point=float(pt_unc[k][m]),
                ci_lo=float(np.percentile(arr, 2.5)),
                ci_hi=float(np.percentile(arr, 97.5)),
                boot_sd=float(np.std(arr, ddof=1)),
            ))
    df_unc = pd.DataFrame(rows_unc)
    df_unc.to_csv(os.path.join(RES, "V80_UNCALIBRATED_AUDIT.csv"), index=False)

    print("\n=== D_replace (48 s & Pooled, B=5,000, seed=42) ===")
    sub_r = df_rep[df_rep.metric.isin(["D_rep_AE", "D_rep_AN", "dRel_AE", "dRel_AN"])]
    print(sub_r[["scope", "direction", "metric", "point", "ci_lo", "ci_hi", "ub95"]].to_string(index=False))

    print("\n=== Uncalibrated Audit (G_uncal_E, G_uncal_N, G_uncal_M, bias_E) ===")
    sub_u = df_unc[df_unc.metric.isin(["G_uncal_E", "G_uncal_N", "G_uncal_M", "G_uncal_S19", "bias_E", "bias_N", "bias_M", "bias_P"])]
    print(sub_u[["scope", "cohort", "metric", "point", "ci_lo", "ci_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
