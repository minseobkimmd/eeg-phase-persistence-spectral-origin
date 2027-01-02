# -*- coding: utf-8 -*-
"""v56 Common-Denominator Absolute Risk Contrast D = [(R_M - R_MP) - (R_E - R_EP)] / R_P
using the exact unified 5,000-draw paired both-cohort bootstrap (seed=42, identical to v45).

Verifies that the spectral averaging-order effect is invariant to expressing incremental
MSE reductions on the common direct-phase baseline MSE scale (R_P) rather than separate
baseline denominators (R_M vs R_E).
"""
import os
import sys
import time
import numpy as np
import pandas as pd

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ_ROOT = V13_ROOT if os.path.isdir(os.path.join(V13_ROOT, "code")) else os.path.dirname(V13_ROOT)
RES_PROJ = os.environ.get(
    "EEG_RESULTS_DIR",
    os.path.join(PROJ_ROOT, "results") if os.path.isdir(os.path.join(PROJ_ROOT, "results"))
    else os.path.join(V13_ROOT, "04_results"),
)
RES_V13 = os.path.join(V13_ROOT, "04_results")

sys.path.insert(0, os.path.join(V13_ROOT, "06_code"))
import v45_v16_redundancy_and_unified_ci as v45


def main():
    t0 = time.time()
    raw = pd.read_csv(os.path.join(RES_V13, "V36_SHAPLEY_RAW.csv"))
    cols = ["P_n", "Y_n", "A_M", "A_W", "A_log", "A_N", "A_E", "A_mag"]
    _, td = v45.pivot_by_dur(raw, "tdbrain", cols)
    _, do = v45.pivot_by_dur(raw, "dortmund", cols)
    n_td = td[48]["Y_n"].shape[0]
    n_do = do[48]["Y_n"].shape[0]
    print(f"Loaded TDBRAIN={n_td}, Dortmund={n_do}", flush=True)

    def eval_one_dir(tr, te):
        ytr, yte = tr["Y_n"], te["Y_n"]
        specs = {
            "P": ["P_n"], "M": ["A_M"], "N": ["A_N"], "E": ["A_E"],
            "MP": ["A_M", "P_n"], "NP": ["A_N", "P_n"], "EP": ["A_E", "P_n"],
        }
        R = {}
        for name, fs in specs.items():
            R[name], _ = v45.fit_eval_batch([tr[f] for f in fs], ytr, [te[f] for f in fs], yte)
        return dict(
            D_M_minus_E=((R["M"] - R["MP"]) - (R["E"] - R["EP"])) / R["P"],
            D_M_minus_N=((R["M"] - R["MP"]) - (R["N"] - R["NP"])) / R["P"],
            D_M_on_P=(R["M"] - R["MP"]) / R["P"],
            D_N_on_P=(R["N"] - R["NP"]) / R["P"],
            D_E_on_P=(R["E"] - R["EP"]) / R["P"],
            Delta_rel_ME=(1.0 - R["MP"] / R["M"]) - (1.0 - R["EP"] / R["E"]),
        )

    def eval_all(idx_td, idx_do):
        res_by_dur = {}
        for dur in v45.DURS:
            tr_td = {c: td[dur][c][idx_td] for c in cols}
            tr_do = {c: do[dur][c][idx_do] for c in cols}
            d1 = eval_one_dir(tr_td, tr_do)
            d2 = eval_one_dir(tr_do, tr_td)
            res_by_dur[dur] = {k: 0.5 * (d1[k] + d2[k]) for k in d1.keys()}
        keys = list(res_by_dur[48].keys())
        out = {}
        for dur in v45.DURS:
            out[f"dur_{dur}s"] = res_by_dur[dur]
        out["pooled_all"] = {k: float(np.mean([res_by_dur[d][k] for d in v45.DURS])) for k in keys}
        out["pooled_ge16"] = {k: float(np.mean([res_by_dur[d][k] for d in [16, 32, 48]])) for k in keys}
        return out

    pt = eval_all(np.arange(n_td), np.arange(n_do))
    scopes = list(pt.keys())
    keys = list(pt["dur_48s"].keys())
    boots = {sc: {k: np.empty(v45.B_BOOT) for k in keys} for sc in scopes}

    rng = np.random.default_rng(v45.SEED)
    for b in range(v45.B_BOOT):
        it = rng.integers(0, n_td, n_td)
        idd = rng.integers(0, n_do, n_do)
        rb = eval_all(it, idd)
        for sc in scopes:
            for k in keys:
                boots[sc][k][b] = rb[sc][k]
        if (b + 1) % 1000 == 0:
            print(f"  bootstrap {b+1}/{v45.B_BOOT} ({time.time()-t0:.1f}s)", flush=True)

    rows = []
    for sc in scopes:
        for k in keys:
            arr = boots[sc][k]
            rows.append(dict(
                scope=sc, metric=k,
                point_pp=100.0 * pt[sc][k],
                ci_lo_pp=100.0 * float(np.percentile(arr, 2.5)),
                ci_hi_pp=100.0 * float(np.percentile(arr, 97.5)),
                ub95_pp=100.0 * float(np.percentile(arr, 95.0)),
            ))
    df = pd.DataFrame(rows)
    for d in dict.fromkeys([RES_V13, RES_PROJ]):
        df.to_csv(os.path.join(d, "V56_COMMON_DENOM_CONTRAST.csv"), index=False)

    print("\n=== COMMON-DENOMINATOR ABSOLUTE RISK CONTRAST D (pp of R_P, B=5,000, seed=42) ===", flush=True)
    sub = df[df.metric.isin(["D_M_minus_E", "D_M_minus_N", "D_M_on_P", "D_E_on_P", "Delta_rel_ME"])]
    print(sub.pivot(index="scope", columns="metric", values="point_pp").round(3).to_string(), flush=True)
    print("\n--- 48 s & Pooled Details ---", flush=True)
    for sc in ["dur_48s", "pooled_all", "pooled_ge16"]:
        for m in ["D_M_minus_E", "D_M_minus_N", "D_M_on_P", "D_E_on_P"]:
            r = df[(df.scope == sc) & (df.metric == m)].iloc[0]
            print(f"  {sc:11s} | {m:12s}: {r['point_pp']:+6.2f} pp [{r['ci_lo_pp']:+6.2f}, {r['ci_hi_pp']:+6.2f}] (UB95={r['ub95_pp']:+5.2f})", flush=True)


if __name__ == "__main__":
    main()
