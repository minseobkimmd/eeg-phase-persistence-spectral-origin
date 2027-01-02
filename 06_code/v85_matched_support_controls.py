# -*- coding: utf-8 -*-
"""v85 Matched-Support Controls:
  Part A: Matched 4-s circular support x 2x2 phase-randomization factorial (50 reps, 48 s, O1/O2),
          plus paired Real-minus-Random contrasts for both original valid (V38) and circular supports.
  Part B: Whole-scalp 624-cell (24 ch x 26 freqs 5-30 Hz) matched 4-s circular support with
          duplicate-free two-sample delete-1 jackknife 95% CIs and valid-sample-fraction (Lv/T) audit.

Outputs (pure aggregate CSVs; zero participant-level data, zero hardcoded paths):
  04_results/V85_CIRCULAR_2X2_FACTORIAL_SUMMARY.csv
  04_results/V85_WHOLE_SCALP_CIRCULAR_JACKKNIFE.csv
  04_results/V85_WHOLE_SCALP_CIRCULAR_BY_FREQ.csv
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.fft import rfft, irfft, fft, ifft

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
METRICS = ["G_P_to_E", "G_M", "G_N", "G_E", "Delta_M_E"]


def phi_complex(rho):
    ab = np.abs(rho)
    return np.where(ab > 1e-15, (rho / np.maximum(ab, 1e-15)) * gaussian_C1(ab), 0.0)


def eval_ext_48(d_td, d_do, pk, yk):
    dat = {"tdbrain": d_td, "dortmund": d_do}
    models = [("P", [pk]), ("M", ["M"]), ("N", ["N"]), ("E", ["E"]),
              ("MP", ["M", pk]), ("NP", ["N", pk]), ("EP", ["E", pk])]
    dirs = []
    for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
        tr, te = dat[tr_ds], dat[te_ds]
        ntr, nte = tr[yk].shape[0], te[yk].shape[0]
        o1, o2 = np.ones(ntr), np.ones(nte)
        R = {}
        for mn, fs in models:
            pr = np.empty((nte, 2))
            for j in range(2):
                Xtr = np.column_stack([o1] + [tr[f][:, j] for f in fs])
                Xte = np.column_stack([o2] + [te[f][:, j] for f in fs])
                coef = np.linalg.solve(Xtr.T @ Xtr + 1e-12 * np.eye(Xtr.shape[1]), Xtr.T @ tr[yk][:, j])
                pr[:, j] = Xte @ coef
            R[mn] = float(np.mean((te[yk] - pr) ** 2))
        g = lambda a, b: 100.0 * (1.0 - R[b] / R[a])
        gm, gn, ge = g("M", "MP"), g("N", "NP"), g("E", "EP")
        dirs.append((g("P", "E"), gm, gn, ge, gm - ge))
    return np.mean(dirs, axis=0)


def summarize_block(support_label, cell_dict):
    rows = []
    for cell_name, arr in cell_dict.items():
        # arr shape: (n_reps, 5) matching METRICS
        rec = {"support": support_label, "cell": cell_name, "n_reps": int(arr.shape[0])}
        for j, mname in enumerate(METRICS):
            vals = arr[:, j]
            rec[f"{mname}_mean"] = float(np.mean(vals))
            rec[f"{mname}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            rec[f"{mname}_q025"] = float(np.percentile(vals, 2.5))
            rec[f"{mname}_q975"] = float(np.percentile(vals, 97.5))
        rows.append(rec)
    return rows


def run_part_a_circular_2x2(R_reps=50, seed=20268500):
    print(f"\n=== PART A: Matched Circular 4-s x 2x2 Phase-Randomization Factorial ({R_reps} reps) ===", flush=True)
    t0 = time.time()
    h = morlet_kernel(FS, F0, omega0=OMEGA)
    Lv = T - len(h) + 1
    k = np.rint(CYC * FS / F0).astype(int)
    k = k[k < Lv]
    ML = (CYC[:len(k)] >= 0.5) & (CYC[:len(k)] <= 5.0)
    k_ml = k[ML]
    H_T = np.fft.fft(h, n=T)
    nf = T // 2 + 1
    H2 = np.abs(H_T[:nf]) ** 2

    raw = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    r48 = raw[(raw.valid_24) & (raw.n_epochs == 12)]

    X_all = {}
    base = {}
    for ds in ["tdbrain", "dortmund"]:
        subs = sorted(r48[r48.dataset == ds]["subject"].astype(str).unique())
        sub_set = set(subs)
        cdir = os.path.join(RES_PROJ, f"cache_{ds}")
        smap = {}
        for fn in os.listdir(cdir):
            if not fn.endswith(".npz"):
                continue
            z = np.load(os.path.join(cdir, fn), allow_pickle=True)
            s = str(z["subject"])
            if s in sub_set:
                d = z["data"].astype(np.float64)
                smap[s] = np.concatenate([d[:12], d[-12:][::-1]], axis=0)
        AB = np.array([smap[s] for s in subs], dtype=np.float64)  # (N, 24, 2, T)
        N = AB.shape[0]
        X_all[ds] = rfft(AB, axis=-1, workers=-1)

        Xc = fft(AB, n=T, axis=-1, workers=-1)
        Zc = ifft(Xc * H_T[None, None, None, :], axis=-1, workers=-1)
        mag = np.abs(Zc)
        uc = np.where(mag > 1e-15, Zc / np.maximum(mag, 1e-15), 0.0)
        Fu = fft(uc, n=T, axis=-1, workers=-1)
        ac = ifft(Fu * np.conj(Fu), axis=-1, workers=-1)[:, :, :, k_ml]
        Pr = np.abs(ac[:, :12].sum(axis=1) / (12.0 * T)).mean(axis=-1)
        Yr = np.abs(ac[:, 12:].sum(axis=1) / (12.0 * T)).mean(axis=-1)

        Wsp = (np.abs(X_all[ds][:, :12]) ** 2) * H2[None, None, None, :]
        G = np.zeros((N, 12, 2, T), dtype=np.complex128)
        G[:, :, :, :nf] = Wsp
        acs = ifft(G, axis=-1, workers=-1)
        Ep = np.real(acs[:, :, :, 0])
        rho = acs[:, :, :, k_ml] / np.maximum(Ep[:, :, :, None], 1e-30)
        we = Ep / Ep.sum(axis=1, keepdims=True)
        M = gaussian_C1(np.abs((we[:, :, :, None] * rho).sum(axis=1))).mean(axis=-1)
        N_ = gaussian_C1(np.abs(rho.mean(axis=1))).mean(axis=-1)
        E = np.abs(phi_complex(rho).mean(axis=1)).mean(axis=-1)
        base[ds] = dict(Pr=Pr, Yr=Yr, M=M, N=N_, E=E)

    rr = eval_ext_48(base["tdbrain"], base["dortmund"], "Pr", "Yr")
    print(f"  CIRC REAL_REAL parity: GP2E={rr[0]:+.2f}% GM={rr[1]:+.2f}% GN={rr[2]:+.2f}% GE={rr[3]:+.2f}% dG={rr[4]:+.2f}pp", flush=True)
    assert abs(rr[0] - 3.21) < 0.02, f"Parity failed GP2E={rr[0]}"
    assert abs(rr[1] - 12.22) < 0.02, f"Parity failed GM={rr[1]}"
    assert abs(rr[3] - 0.52) < 0.02, f"Parity failed GE={rr[3]}"
    assert abs(rr[4] - 11.70) < 0.02, f"Parity failed dG={rr[4]}"

    rng = np.random.default_rng(seed)
    c_cells = {
        "1_REAL_REAL": np.tile(rr, (R_reps, 1)),
        "2_NULL_A_REAL_B": np.empty((R_reps, 5)),
        "3_REAL_A_NULL_B": np.empty((R_reps, 5)),
        "4_NULL_BOTH": np.empty((R_reps, 5)),
        "5_REAL_MINUS_NULL_BOTH": np.empty((R_reps, 5)),
        "6_INTERACTION_2x2": np.empty((R_reps, 5)),
    }
    for r in range(R_reps):
        nd = {}
        for ds in ["tdbrain", "dortmund"]:
            N = X_all[ds].shape[0]
            Pn = np.empty((N, 2))
            Yn = np.empty((N, 2))
            chunk = 60
            for s0 in range(0, N, chunk):
                s1 = min(N, s0 + chunk)
                m = s1 - s0
                phi = rng.uniform(0.0, 2.0 * np.pi, size=(m, 24, nf))
                rot = np.exp(1j * phi)
                rot[:, :, 0] = 1.0
                rot[:, :, -1] = 1.0
                xr = irfft(X_all[ds][s0:s1] * rot[:, :, None, :], n=T, axis=-1, workers=-1)
                Zc = ifft(fft(xr, n=T, axis=-1, workers=-1) * H_T[None, None, None, :], axis=-1, workers=-1)
                mag = np.abs(Zc)
                uc = np.where(mag > 1e-15, Zc / np.maximum(mag, 1e-15), 0.0)
                Fu = fft(uc, n=T, axis=-1, workers=-1)
                ac = ifft(Fu * np.conj(Fu), axis=-1, workers=-1)[:, :, :, k_ml]
                Pn[s0:s1] = np.abs(ac[:, :12].sum(axis=1) / (12.0 * T)).mean(axis=-1)
                Yn[s0:s1] = np.abs(ac[:, 12:].sum(axis=1) / (12.0 * T)).mean(axis=-1)
            d = dict(base[ds])
            d["Pn"] = Pn
            d["Yn"] = Yn
            nd[ds] = d
        nr = eval_ext_48(nd["tdbrain"], nd["dortmund"], "Pn", "Yr")
        rn = eval_ext_48(nd["tdbrain"], nd["dortmund"], "Pr", "Yn")
        nn = eval_ext_48(nd["tdbrain"], nd["dortmund"], "Pn", "Yn")
        c_cells["2_NULL_A_REAL_B"][r] = nr
        c_cells["3_REAL_A_NULL_B"][r] = rn
        c_cells["4_NULL_BOTH"][r] = nn
        c_cells["5_REAL_MINUS_NULL_BOTH"][r] = rr - nn
        c_cells["6_INTERACTION_2x2"][r] = (rr - nr) - (rn - nn)
        if (r + 1) % 10 == 0:
            print(f"  circular 2x2 rep {r + 1}/{R_reps} ({time.time() - t0:.1f}s)", flush=True)

    # Original valid-convolution 2x2 paired summary from V38_2X2_FACTORIAL_50REP_RAW.csv
    df_v38 = pd.read_csv(os.path.join(RES_V13, "V38_2X2_FACTORIAL_50REP_RAW.csv"))
    v_cells = {}
    for cname in ["1_REAL_REAL", "2_NULL_A_REAL_B", "3_REAL_A_NULL_B", "4_NULL_BOTH"]:
        sub = df_v38[df_v38.cell == cname].sort_values("rep")
        v_cells[cname] = sub[METRICS].to_numpy(dtype=np.float64) * 100.0
    v_cells["5_REAL_MINUS_NULL_BOTH"] = v_cells["1_REAL_REAL"] - v_cells["4_NULL_BOTH"]
    sub_int = df_v38[df_v38.cell == "5_INTERACTION_2x2"].sort_values("rep")
    v_cells["6_INTERACTION_2x2"] = sub_int[METRICS].to_numpy(dtype=np.float64) * 100.0

    rows = summarize_block("Valid_Original", v_cells) + summarize_block("Circular_Matched", c_cells)
    out_df = pd.DataFrame(rows)
    out_path = os.path.join(RES_V13, "V85_CIRCULAR_2X2_FACTORIAL_SUMMARY.csv")
    out_df.to_csv(out_path, index=False)
    print(f"  Saved {out_path} ({len(out_df)} rows, {time.time() - t0:.1f}s)", flush=True)
    for _, r_ in out_df.iterrows():
        print(f"  [{r_.support:16s}] {r_.cell:22s}: GP2E={r_.G_P_to_E_mean:+6.2f} [{r_.G_P_to_E_q025:+6.2f},{r_.G_P_to_E_q975:+6.2f}] | "
              f"GM={r_.G_M_mean:+6.2f} | GE={r_.G_E_mean:+6.2f} | dG={r_.Delta_M_E_mean:+6.2f}", flush=True)


def fit_ols1(x, y):
    mx, my = x.mean(axis=0), y.mean(axis=0)
    dx, dy = x - mx, y - my
    b1 = (dx * dy).sum(axis=0) / np.maximum((dx * dx).sum(axis=0), 1e-18)
    return my - b1 * mx, b1


def fit_ols2(x1, x2, y):
    m1, m2, my = x1.mean(axis=0), x2.mean(axis=0), y.mean(axis=0)
    u1, u2, uy = x1 - m1, x2 - m2, y - my
    s11, s22, s12 = (u1 * u1).sum(axis=0), (u2 * u2).sum(axis=0), (u1 * u2).sum(axis=0)
    s1y, s2y = (u1 * uy).sum(axis=0), (u2 * uy).sum(axis=0)
    det = np.maximum(s11 * s22 - s12 * s12, 1e-18)
    b1 = (s22 * s1y - s12 * s2y) / det
    b2 = (s11 * s2y - s12 * s1y) / det
    return my - b1 * m1 - b2 * m2, b1, b2


def eval_dir_624(tr, te):
    a0P, a1P = fit_ols1(tr["P"], tr["Y"])
    a0M, a1M = fit_ols1(tr["M"], tr["Y"])
    a0N, a1N = fit_ols1(tr["N"], tr["Y"])
    a0E, a1E = fit_ols1(tr["E"], tr["Y"])
    b0M, b1M, b2M = fit_ols2(tr["M"], tr["P"], tr["Y"])
    b0N, b1N, b2N = fit_ols2(tr["N"], tr["P"], tr["Y"])
    b0E, b1E, b2E = fit_ols2(tr["E"], tr["P"], tr["Y"])
    rP = ((te["Y"] - (a0P + a1P * te["P"])) ** 2).mean(axis=0)
    rM = ((te["Y"] - (a0M + a1M * te["M"])) ** 2).mean(axis=0)
    rN = ((te["Y"] - (a0N + a1N * te["N"])) ** 2).mean(axis=0)
    rE = ((te["Y"] - (a0E + a1E * te["E"])) ** 2).mean(axis=0)
    rMP = ((te["Y"] - (b0M + b1M * te["M"] + b2M * te["P"])) ** 2).mean(axis=0)
    rNP = ((te["Y"] - (b0N + b1N * te["N"] + b2N * te["P"])) ** 2).mean(axis=0)
    rEP = ((te["Y"] - (b0E + b1E * te["E"] + b2E * te["P"])) ** 2).mean(axis=0)
    r0 = ((te["Y"] - tr["Y"].mean(axis=0)) ** 2).mean(axis=0)
    q2E = 1.0 - rE / np.maximum(r0, 1e-18)
    gP2E = 100.0 * (1.0 - rE / np.maximum(rP, 1e-18))
    gM = 100.0 * (1.0 - rMP / np.maximum(rM, 1e-18))
    gN = 100.0 * (1.0 - rNP / np.maximum(rN, 1e-18))
    gE = 100.0 * (1.0 - rEP / np.maximum(rE, 1e-18))
    return q2E, gP2E, gM, gN, gE, gM - gE


def eval_bi_624(td, do):
    r1 = eval_dir_624(td, do)
    r2 = eval_dir_624(do, td)
    return tuple(0.5 * (a + b) for a, b in zip(r1, r2))


def run_part_b_whole_scalp_circular_jk():
    print("\n=== PART B: Whole-Scalp 624-Cell Matched Circular Support + Delete-1 Jackknife ===", flush=True)
    t0 = time.time()
    d63 = np.load(os.path.join(RES_V13, "V63_WHOLE_SCALP_RAW_CACHE.npz"))
    d78 = np.load(os.path.join(RES_V13, "V78_WHOLE_SCALP_CIRC_CACHE.npz"))
    n_td = d63["td_P"].shape[0]
    n_do = d63["do_P"].shape[0]
    n_cells = 24 * 26

    td_orig = {k: d63[f"td_{k}"].astype(np.float64).reshape(n_td, n_cells) for k in ("P", "Y", "M", "N", "E")}
    do_orig = {k: d63[f"do_{k}"].astype(np.float64).reshape(n_do, n_cells) for k in ("P", "Y", "M", "N", "E")}
    td_circ = {
        "P": d78["td_Pc"].astype(np.float64).reshape(n_td, n_cells),
        "Y": d78["td_Yc"].astype(np.float64).reshape(n_td, n_cells),
        "M": td_orig["M"], "N": td_orig["N"], "E": td_orig["E"],
    }
    do_circ = {
        "P": d78["do_Pc"].astype(np.float64).reshape(n_do, n_cells),
        "Y": d78["do_Yc"].astype(np.float64).reshape(n_do, n_cells),
        "M": do_orig["M"], "N": do_orig["N"], "E": do_orig["E"],
    }

    freqs = np.arange(5, 31)
    band_defs = [
        ("Theta (5-7 Hz)", np.tile((freqs >= 5) & (freqs <= 7), 24)),
        ("Alpha (8-12 Hz)", np.tile((freqs >= 8) & (freqs <= 12), 24)),
        ("Low Beta (13-20 Hz)", np.tile((freqs >= 13) & (freqs <= 20), 24)),
        ("High Beta (21-30 Hz)", np.tile((freqs >= 21) & (freqs <= 30), 24)),
        ("All (5-30 Hz)", np.ones(n_cells, dtype=bool)),
    ]
    n_bands = len(band_defs)

    def agg(tup):
        out = np.empty((6, n_bands), dtype=np.float64)
        for mi, arr in enumerate(tup):
            for bi, (_, mask) in enumerate(band_defs):
                out[mi, bi] = arr[mask].mean()
        return out

    orig_cells = eval_bi_624(td_orig, do_orig)
    circ_cells = eval_bi_624(td_circ, do_circ)
    pt = agg(circ_cells)

    jk_td = np.empty((n_td, 6, n_bands), dtype=np.float64)
    for i in range(n_td):
        keep = np.ones(n_td, dtype=bool)
        keep[i] = False
        jk_td[i] = agg(eval_bi_624({k: v[keep] for k, v in td_circ.items()}, do_circ))
    jk_do = np.empty((n_do, 6, n_bands), dtype=np.float64)
    for j in range(n_do):
        keep = np.ones(n_do, dtype=bool)
        keep[j] = False
        jk_do[j] = agg(eval_bi_624(td_circ, {k: v[keep] for k, v in do_circ.items()}))

    var_td = ((n_td - 1) / n_td) * ((jk_td - jk_td.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    var_do = ((n_do - 1) / n_do) * ((jk_do - jk_do.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    jk_se = np.sqrt(var_td + var_do)

    z = 1.96
    band_rows = []
    for bi, (bname, mask) in enumerate(band_defs):
        q2e = pt[0, bi]
        gp2e, gp2e_se = pt[1, bi], jk_se[1, bi]
        gm, gn = pt[2, bi], pt[3, bi]
        ge, ge_se = pt[4, bi], jk_se[4, bi]
        dg, dg_se = pt[5, bi], jk_se[5, bi]
        band_rows.append({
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
            "Delta_G": dg,
            "Delta_G_jk_se": dg_se,
            "Delta_G_jk_lo": dg - z * dg_se,
            "Delta_G_jk_hi": dg + z * dg_se,
            "pct_cells_GP2E_pos": float((circ_cells[1][mask] > 0).mean() * 100.0),
            "pct_cells_dG_pos": float((circ_cells[5][mask] > 0).mean() * 100.0),
        })

    df_band = pd.DataFrame(band_rows)
    band_path = os.path.join(RES_V13, "V85_WHOLE_SCALP_CIRCULAR_JACKKNIFE.csv")
    df_band.to_csv(band_path, index=False)

    # Per-frequency table with valid sample fraction Lv(f)/T
    lv_frac = np.array([(T - len(morlet_kernel(FS, float(f), omega0=OMEGA)) + 1) / float(T) for f in freqs])
    freq_rows = []
    for fi, f0 in enumerate(freqs):
        o_gp = float(orig_cells[1].reshape(24, 26)[:, fi].mean())
        c_gp = float(circ_cells[1].reshape(24, 26)[:, fi].mean())
        o_gm = float(orig_cells[2].reshape(24, 26)[:, fi].mean())
        c_gm = float(circ_cells[2].reshape(24, 26)[:, fi].mean())
        o_gn = float(orig_cells[3].reshape(24, 26)[:, fi].mean())
        c_gn = float(circ_cells[3].reshape(24, 26)[:, fi].mean())
        o_ge = float(orig_cells[4].reshape(24, 26)[:, fi].mean())
        c_ge = float(circ_cells[4].reshape(24, 26)[:, fi].mean())
        o_dg = float(orig_cells[5].reshape(24, 26)[:, fi].mean())
        c_dg = float(circ_cells[5].reshape(24, 26)[:, fi].mean())
        freq_rows.append({
            "freq_hz": int(f0),
            "valid_frac": float(lv_frac[fi]),
            "orig_GP2E": o_gp, "circ_GP2E": c_gp, "diff_GP2E": o_gp - c_gp,
            "orig_GM": o_gm, "circ_GM": c_gm,
            "orig_GN": o_gn, "circ_GN": c_gn,
            "orig_GE": o_ge, "circ_GE": c_ge,
            "orig_dG": o_dg, "circ_dG": c_dg,
        })
    df_freq = pd.DataFrame(freq_rows)
    freq_path = os.path.join(RES_V13, "V85_WHOLE_SCALP_CIRCULAR_BY_FREQ.csv")
    df_freq.to_csv(freq_path, index=False)

    print(f"  Saved {band_path} and {freq_path} ({time.time() - t0:.1f}s)", flush=True)
    print(df_band[["band", "n_cells", "Q2_E", "G_P2E", "G_P2E_jk_lo", "G_P2E_jk_hi",
                   "G_M", "G_N", "G_E", "G_E_jk_lo", "G_E_jk_hi",
                   "Delta_G", "Delta_G_jk_lo", "Delta_G_jk_hi",
                   "pct_cells_GP2E_pos", "pct_cells_dG_pos"]].to_string(index=False))
    r_orig = np.corrcoef(df_freq["valid_frac"], df_freq["orig_GP2E"])[0, 1]
    r_circ = np.corrcoef(df_freq["valid_frac"], df_freq["circ_GP2E"])[0, 1]
    r_diff = np.corrcoef(df_freq["valid_frac"], df_freq["diff_GP2E"])[0, 1]
    print(f"  26-freq corr(Lv/T, orig GP2E)={r_orig:+.3f}, corr(Lv/T, circ GP2E)={r_circ:+.3f}, corr(Lv/T, orig-circ)={r_diff:+.3f}", flush=True)


def main():
    run_part_a_circular_2x2(R_reps=50, seed=20268500)
    run_part_b_whole_scalp_circular_jk()


if __name__ == "__main__":
    main()
