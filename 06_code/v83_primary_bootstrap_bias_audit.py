# -*- coding: utf-8 -*-
"""v83 Primary Occipital Bootstrap Bias Audit (exact unified seed=42, B=5,000 bootstrap).

Quantifies nested-OLS refitting bootstrap shift (boot_mean - point), SE, raw vs.
additively recentered 95% two-sided CIs, and raw vs. additively recentered one-sided
95% upper bounds for primary occipital (O1/O2) G_E, G_N, G_M, D_replace(A_E), and
D_replace(A_N) at 48 s and pooled across 4-48 s (matching Table 2 and Table S4a).
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "04_results")
DURS = [4, 8, 16, 32, 48]


def mse2(Xtr, ytr, Xte, yte):
    out = 0.0
    for ch in (0, 1):
        A = np.column_stack([np.ones(len(ytr))] + [x[:, ch] for x in Xtr])
        Ate = np.column_stack([np.ones(len(yte))] + [x[:, ch] for x in Xte])
        coef = np.linalg.lstsq(A, ytr[:, ch], rcond=None)[0]
        out += np.mean((yte[:, ch] - Ate @ coef) ** 2)
    return 0.5 * out


def eval_all(td, do):
    res_d = {}
    for d in DURS:
        vals = []
        for t1, t2 in [(td[d], do[d]), (do[d], td[d])]:
            mM = mse2([t1["A_M"]], t1["Y_n"], [t2["A_M"]], t2["Y_n"])
            mN = mse2([t1["A_N"]], t1["Y_n"], [t2["A_N"]], t2["Y_n"])
            mE = mse2([t1["A_E"]], t1["Y_n"], [t2["A_E"]], t2["Y_n"])
            mMP = mse2([t1["A_M"], t1["P_n"]], t1["Y_n"], [t2["A_M"], t2["P_n"]], t2["Y_n"])
            mNP = mse2([t1["A_N"], t1["P_n"]], t1["Y_n"], [t2["A_N"], t2["P_n"]], t2["Y_n"])
            mEP = mse2([t1["A_E"], t1["P_n"]], t1["Y_n"], [t2["A_E"], t2["P_n"]], t2["Y_n"])
            mME = mse2([t1["A_M"], t1["A_E"]], t1["Y_n"], [t2["A_M"], t2["A_E"]], t2["Y_n"])
            mMN = mse2([t1["A_M"], t1["A_N"]], t1["Y_n"], [t2["A_M"], t2["A_N"]], t2["Y_n"])
            vals.append([
                100.0 * (1.0 - mEP / mE),
                100.0 * (1.0 - mNP / mN),
                100.0 * (1.0 - mMP / mM),
                100.0 * (mME / mMP - 1.0),
                100.0 * (mMN / mMP - 1.0),
            ])
        res_d[d] = np.mean(vals, axis=0)
    res_d["Pooled"] = np.mean([res_d[d] for d in DURS], axis=0)
    return res_d


def main():
    df = pd.read_csv(os.path.join(RES, "V36_SHAPLEY_RAW.csv"))
    td_subs = sorted(df[df.dataset == "tdbrain"]["subject"].astype(str).unique())
    do_subs = sorted(df[df.dataset == "dortmund"]["subject"].astype(str).unique())
    n_td, n_do = len(td_subs), len(do_subs)
    cols = ["P_n", "Y_n", "A_M", "A_N", "A_E"]

    def load_d(ds, subs):
        s = df[df.dataset == ds]
        return {
            d: {
                c: s[s.duration_s == d].pivot(index="subject", columns="channel", values=c).loc[subs, ["O1", "O2"]].to_numpy(float)
                for c in cols
            }
            for d in DURS
        }

    td_d, do_d = load_d("tdbrain", td_subs), load_d("dortmund", do_subs)
    pt = eval_all(td_d, do_d)

    rng = np.random.default_rng(42)
    B = 5000
    boots = {k: np.empty((B, 5), dtype=float) for k in [48, "Pooled"]}
    for b in range(B):
        it = rng.integers(0, n_td, n_td)
        id_ = rng.integers(0, n_do, n_do)
        td_b = {d: {c: td_d[d][c][it] for c in cols} for d in DURS}
        do_b = {d: {c: do_d[d][c][id_] for c in cols} for d in DURS}
        r = eval_all(td_b, do_b)
        boots[48][b] = r[48]
        boots["Pooled"][b] = r["Pooled"]

    metrics = ["G_E", "G_N", "G_M", "D_rep_AE", "D_rep_AN"]
    rows = []
    for sc in [48, "Pooled"]:
        for j, m in enumerate(metrics):
            p = float(pt[sc][j])
            arr = boots[sc][:, j]
            bm = float(np.mean(arr))
            bias = bm - p
            se = float(np.std(arr, ddof=1))
            lo, hi = np.percentile(arr, [2.5, 97.5])
            ub_raw = float(np.percentile(arr, 95.0))
            rows.append(dict(
                scope=str(sc),
                metric=m,
                point=round(p, 4),
                boot_mean=round(bm, 4),
                boot_bias_pp=round(bias, 4),
                boot_se_pp=round(se, 4),
                bias_in_se=round(bias / se, 3),
                ci_lo_raw=round(float(lo), 4),
                ci_hi_raw=round(float(hi), 4),
                ci_lo_rec=round(float(lo - bias), 4),
                ci_hi_rec=round(float(hi - bias), 4),
                ub95_raw=round(ub_raw, 4),
                ub95_rec=round(float(ub_raw - bias), 4),
            ))

    out_path = os.path.join(RES, "V83_PRIMARY_BOOTSTRAP_BIAS_AUDIT.csv")
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
