# -*- coding: utf-8 -*-
"""v84 Duplicate-free two-sample delete-1 jackknife and fixed-model test-cohort
delta-method inference for whole-scalp 624-cell band summaries (NeuroImage v32).

Reads V63_WHOLE_SCALP_RAW_CACHE.npz (TDBRAIN n=570, Dortmund n=606; 24 channels x
26 frequencies 5-30 Hz, 48-s bidirectional single-channel OLS) and writes a pure
5-row aggregate CSV: 04_results/V84_WHOLE_SCALP_JACKKNIFE.csv.
"""
import os
import numpy as np
import pandas as pd

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.environ.get("EEG_RESULTS_DIR", os.path.join(V13_ROOT, "04_results"))


def fit_ols1(x, y):
    mx = x.mean(axis=0)
    my = y.mean(axis=0)
    dx = x - mx
    dy = y - my
    b1 = (dx * dy).sum(axis=0) / np.maximum((dx * dx).sum(axis=0), 1e-18)
    b0 = my - b1 * mx
    return b0, b1


def fit_ols2(x1, x2, y):
    m1 = x1.mean(axis=0)
    m2 = x2.mean(axis=0)
    my = y.mean(axis=0)
    u1 = x1 - m1
    u2 = x2 - m2
    uy = y - my
    s11 = (u1 * u1).sum(axis=0)
    s22 = (u2 * u2).sum(axis=0)
    s12 = (u1 * u2).sum(axis=0)
    s1y = (u1 * uy).sum(axis=0)
    s2y = (u2 * uy).sum(axis=0)
    det = np.maximum(s11 * s22 - s12 * s12, 1e-18)
    b1 = (s22 * s1y - s12 * s2y) / det
    b2 = (s11 * s2y - s12 * s1y) / det
    b0 = my - b1 * m1 - b2 * m2
    return b0, b1, b2


def eval_direction(trP, trY, trM, trN, trE, teP, teY, teM, teN, teE):
    a0P, a1P = fit_ols1(trP, trY)
    a0M, a1M = fit_ols1(trM, trY)
    a0N, a1N = fit_ols1(trN, trY)
    a0E, a1E = fit_ols1(trE, trY)
    b0M, b1M, b2M = fit_ols2(trM, trP, trY)
    b0N, b1N, b2N = fit_ols2(trN, trP, trY)
    b0E, b1E, b2E = fit_ols2(trE, trP, trY)

    rP = ((teY - (a0P + a1P * teP)) ** 2).mean(axis=0)
    rM = ((teY - (a0M + a1M * teM)) ** 2).mean(axis=0)
    rN = ((teY - (a0N + a1N * teN)) ** 2).mean(axis=0)
    rE = ((teY - (a0E + a1E * teE)) ** 2).mean(axis=0)
    rMP = ((teY - (b0M + b1M * teM + b2M * teP)) ** 2).mean(axis=0)
    rNP = ((teY - (b0N + b1N * teN + b2N * teP)) ** 2).mean(axis=0)
    rEP = ((teY - (b0E + b1E * teE + b2E * teP)) ** 2).mean(axis=0)
    r0 = ((teY - trY.mean(axis=0)) ** 2).mean(axis=0)

    q2E = 1.0 - rE / np.maximum(r0, 1e-18)
    gP2E = 100.0 * (1.0 - rE / np.maximum(rP, 1e-18))
    gM = 100.0 * (1.0 - rMP / np.maximum(rM, 1e-18))
    gN = 100.0 * (1.0 - rNP / np.maximum(rN, 1e-18))
    gE = 100.0 * (1.0 - rEP / np.maximum(rE, 1e-18))
    dG = gM - gE
    return q2E, gP2E, gM, gN, gE, dG


def eval_bidirectional(td, do):
    r1 = eval_direction(td["P"], td["Y"], td["M"], td["N"], td["E"],
                        do["P"], do["Y"], do["M"], do["N"], do["E"])
    r2 = eval_direction(do["P"], do["Y"], do["M"], do["N"], do["E"],
                        td["P"], td["Y"], td["M"], td["N"], td["E"])
    return tuple(0.5 * (a + b) for a, b in zip(r1, r2))


def fixed_model_test_se(trE, trP, trY, teE, teP, teY, mask):
    a0, a1 = fit_ols1(trE, trY)
    b0, b1, b2 = fit_ols2(trE, trP, trY)
    e1 = (teY - (a0 + a1 * teE)) ** 2
    e2 = (teY - (b0 + b1 * teE + b2 * teP)) ** 2
    r1 = np.maximum(e1.mean(axis=0), 1e-18)
    r2 = e2.mean(axis=0)
    infl_c = 100.0 * (-(e2 - r2) / r1 + (r2 / (r1 ** 2)) * (e1 - r1))
    infl = infl_c[:, mask].mean(axis=1)
    pt = (100.0 * (1.0 - r2 / r1))[mask].mean()
    se = infl.std(ddof=1) / np.sqrt(len(infl))
    return pt, se


def main():
    cache_path = os.path.join(RES_DIR, "V63_WHOLE_SCALP_RAW_CACHE.npz")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Missing cache: {cache_path}")
    d = np.load(cache_path)
    n_td = d["td_P"].shape[0]
    n_do = d["do_P"].shape[0]
    n_cells = 24 * 26

    td = {k: d[f"td_{k}"].astype(np.float64).reshape(n_td, n_cells) for k in ("P", "Y", "M", "N", "E")}
    do = {k: d[f"do_{k}"].astype(np.float64).reshape(n_do, n_cells) for k in ("P", "Y", "M", "N", "E")}

    freqs = np.arange(5, 31)
    band_defs = [
        ("Theta (5-7 Hz)", np.tile((freqs >= 5) & (freqs <= 7), 24)),
        ("Alpha (8-12 Hz)", np.tile((freqs >= 8) & (freqs <= 12), 24)),
        ("Low Beta (13-20 Hz)", np.tile((freqs >= 13) & (freqs <= 20), 24)),
        ("High Beta (21-30 Hz)", np.tile((freqs >= 21) & (freqs <= 30), 24)),
        ("All (5-30 Hz)", np.ones(n_cells, dtype=bool)),
    ]
    n_bands = len(band_defs)

    def agg_bands(metrics_tuple):
        # metrics_tuple: (q2E, gP2E, gM, gN, gE, dG) each (624,)
        out = np.empty((6, n_bands), dtype=np.float64)
        for mi, arr in enumerate(metrics_tuple):
            for bi, (_, mask) in enumerate(band_defs):
                out[mi, bi] = arr[mask].mean()
        return out

    pt = agg_bands(eval_bidirectional(td, do))

    # Leave-one-out jackknife in TDBRAIN (n_td) and Dortmund (n_do) separately
    jk_td = np.empty((n_td, 6, n_bands), dtype=np.float64)
    for i in range(n_td):
        keep = np.ones(n_td, dtype=bool)
        keep[i] = False
        td_sub = {k: v[keep] for k, v in td.items()}
        jk_td[i] = agg_bands(eval_bidirectional(td_sub, do))

    jk_do = np.empty((n_do, 6, n_bands), dtype=np.float64)
    for j in range(n_do):
        keep = np.ones(n_do, dtype=bool)
        keep[j] = False
        do_sub = {k: v[keep] for k, v in do.items()}
        jk_do[j] = agg_bands(eval_bidirectional(td, do_sub))

    var_td = ((n_td - 1) / n_td) * ((jk_td - jk_td.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    var_do = ((n_do - 1) / n_do) * ((jk_do - jk_do.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    jk_se = np.sqrt(var_td + var_do)

    z = 1.96
    rows = []
    for bi, (bname, mask) in enumerate(band_defs):
        _, s1 = fixed_model_test_se(td["E"], td["P"], td["Y"], do["E"], do["P"], do["Y"], mask)
        _, s2 = fixed_model_test_se(do["E"], do["P"], do["Y"], td["E"], td["P"], td["Y"], mask)
        test_se = 0.5 * np.sqrt(s1 ** 2 + s2 ** 2)

        q2e = pt[0, bi]
        gp2e, gp2e_se = pt[1, bi], jk_se[1, bi]
        gm = pt[2, bi]
        gn = pt[3, bi]
        ge, ge_se = pt[4, bi], jk_se[4, bi]
        dg, dg_se = pt[5, bi], jk_se[5, bi]

        rows.append({
            "band": bname,
            "n_cells": int(mask.sum()),
            "Q2_E": q2e,
            "G_P2E": gp2e,
            "G_P2E_jk_se": gp2e_se,
            "G_P2E_jk_lo": gp2e - z * gp2e_se,
            "G_P2E_jk_hi": gp2e + z * gp2e_se,
            "G_M": gm,
            "G_N": gn,
            "G_E": ge,
            "G_E_jk_se": ge_se,
            "G_E_jk_lo": ge - z * ge_se,
            "G_E_jk_hi": ge + z * ge_se,
            "G_E_test_se": test_se,
            "G_E_test_lo": ge - z * test_se,
            "G_E_test_hi": ge + z * test_se,
            "Delta_G": dg,
            "Delta_G_jk_se": dg_se,
            "Delta_G_jk_lo": dg - z * dg_se,
            "Delta_G_jk_hi": dg + z * dg_se,
        })

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(RES_DIR, "V84_WHOLE_SCALP_JACKKNIFE.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(out_df)} rows)")
    print(out_df[["band", "n_cells", "Q2_E", "G_P2E", "G_P2E_jk_lo", "G_P2E_jk_hi",
                  "G_E", "G_E_jk_lo", "G_E_jk_hi", "G_E_test_lo", "G_E_test_hi",
                  "Delta_G", "Delta_G_jk_lo", "Delta_G_jk_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
