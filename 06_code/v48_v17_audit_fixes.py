# -*- coding: utf-8 -*-
"""v48 Audit Fixes for Manuscript v17:
  Part A: Constant-Power Parametric Regimes — explicitly distinguish:
          (i) Constant EXPECTED filtered power E[E_{i,e}] == 1 (original v31), vs.
          (ii) Constant REALIZED filtered power E_{i,e}^{real} == 1 (exact algebraic control: A_M == A_N to 1e-15).
  Part B: Unified extended-lag lifetime and curve-AUC analysis across 0.5-8, 0.5-12, and 0.5-16 cycles
          at 48 s (Myrov09_Plateau, FullSum09_CDF, FloorSub_Med05, FullSum_Med05, Curve_AUC) using one
          shared 2,000-draw paired both-cohort bootstrap (seed=20264800) with complete G_E 95% CIs.
"""
import argparse
import os
import sys
import time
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
from pacf_core_v7 import FS, CYCLES_COMMON, morlet_kernel, gaussian_C1, lifetime_from_curve

T = 2000
F0 = 10.0
OMEGA = 7.5
CYC = CYCLES_COMMON


def phi_complex(rho):
    ab = np.abs(rho)
    F = gaussian_C1(ab)
    return np.where(ab > 1e-15, (rho / np.maximum(ab, 1e-15)) * F, 0.0)


def generate_gaussian_epoch_from_psd(W_psd, rng):
    shape = W_psd.shape
    zr = rng.standard_normal(shape)
    zi = rng.standard_normal(shape)
    spec = (zr + 1j * zi) * np.sqrt(np.maximum(W_psd, 0.0) / 2.0)
    spec[..., 0] = 0.0
    spec[..., -1] = np.real(spec[..., -1])
    return irfft(spec, n=T, axis=-1)


def ols_1ch_mse(tr_X, tr_y, te_X, te_y):
    A = np.column_stack([np.ones(len(tr_y))] + tr_X)
    Ate = np.column_stack([np.ones(len(te_y))] + te_X)
    coef = np.linalg.lstsq(A, tr_y, rcond=None)[0]
    return float(np.mean((te_y - Ate @ coef) ** 2))


def run_part_a_constant_power_controls(N_subj=600):
    print("=== PART A: Realized vs. Expected Constant-Power Parametric Controls ===", flush=True)
    h = morlet_kernel(FS, F0, omega0=OMEGA)
    H = np.fft.fft(h, n=T)
    freqs = np.fft.rfftfreq(T, d=1.0 / FS)
    nf = len(freqs)
    H2 = np.abs(H[:nf]) ** 2
    Lv = T - len(h) + 1
    k = np.rint(CYC * FS / F0).astype(int)
    k = k[k < Lv]
    ML = (CYC[:len(k)] >= 0.5) & (CYC[:len(k)] <= 5.0)
    k_ml = k[ML]
    nfft_conv = next_fast_len(T + len(h) - 1)
    H_conv = fft(h, n=nfft_conv)
    nfft_ac = next_fast_len(2 * Lv)
    denom_ml = (Lv - k_ml).astype(float)

    rng = np.random.default_rng(20263199)  # exact same seed as v31
    regimes = [
        "1_Stationary",
        "2_Power_Bandwidth_Bursting",
        "3_ConstExpectedPower_Bandwidth_Drift",
        "4_ConstExpectedPower_Freq_Drift",
    ]
    rows = []
    for regime in regimes:
        # Store both standard (unnormalized realized power) and realized-normalized (for regimes 3 & 4)
        cohorts_std = {}
        cohorts_realnorm = {}
        max_am_an_realnorm = 0.0
        for cname in ["train", "test"]:
            f0_sub = rng.normal(10.0, 0.65, size=N_subj)
            bw_sub = np.exp(rng.normal(np.log(0.75), 0.45, size=N_subj))
            snr_sub = np.exp(rng.normal(np.log(6.0), 0.75, size=N_subj))
            burst_sub = rng.uniform(0.0, 1.35, size=N_subj)

            store_s = {c: np.empty(N_subj) for c in ["P", "Y", "M", "N", "E", "Mag"]}
            store_r = {c: np.empty(N_subj) for c in ["P", "Y", "M", "N", "E", "Mag"]}

            chunk = 100
            for s0 in range(0, N_subj, chunk):
                s1 = min(N_subj, s0 + chunk)
                m = s1 - s0
                f_ep = np.broadcast_to(f0_sub[s0:s1, None], (m, 24)).copy()
                bw_ep = np.broadcast_to(bw_sub[s0:s1, None], (m, 24)).copy()
                snr_ep = np.broadcast_to(snr_sub[s0:s1, None], (m, 24)).copy()

                if regime == "2_Power_Bandwidth_Bursting":
                    z = rng.standard_normal((m, 24))
                    b = burst_sub[s0:s1, None]
                    snr_ep = snr_ep * np.exp(b * z)
                    bw_ep = bw_ep * np.exp(-0.25 * b * z)
                elif regime == "3_ConstExpectedPower_Bandwidth_Drift":
                    z = rng.standard_normal((m, 24))
                    b = burst_sub[s0:s1, None]
                    bw_ep = np.clip(bw_ep * np.exp(0.75 * b * z), 0.12, 4.0)
                    snr_ep = snr_ep * np.exp(-0.6 * b * z)
                elif regime == "4_ConstExpectedPower_Freq_Drift":
                    z = rng.standard_normal((m, 24))
                    b = burst_sub[s0:s1, None]
                    f_ep = f_ep + (0.85 * b) * z

                df_grid = freqs[None, None, :] - f_ep[:, :, None]
                lor = (bw_ep[:, :, None] ** 2) / (df_grid ** 2 + bw_ep[:, :, None] ** 2)
                psd = 1.0 + snr_ep[:, :, None] * lor
                if regime in ("3_ConstExpectedPower_Bandwidth_Drift", "4_ConstExpectedPower_Freq_Drift"):
                    filt_pow = (psd * H2[None, None, :]).sum(axis=-1, keepdims=True)
                    psd = psd / np.maximum(filt_pow, 1e-30)

                x = generate_gaussian_epoch_from_psd(psd, rng)  # (m, 24, T)

                # Observed P and Y (exact same for realized-power-normalized epochs since P is rescaling-invariant!)
                x_flat = x.reshape(m * 24, T)
                Xf = fft(x_flat, n=nfft_conv, axis=-1)
                W_sig = ifft(Xf * H_conv[None, :], axis=-1)[:, len(h) - 1:len(h) - 1 + Lv]
                mag = np.abs(W_sig)
                u = np.where(mag > 1e-15, W_sig / np.maximum(mag, 1e-15), 0.0)
                Fu = fft(u, n=nfft_ac, axis=-1)
                ac_u = ifft(Fu * np.conj(Fu), axis=-1)[:, k_ml].reshape(m, 24, len(k_ml))
                P_val = np.abs(ac_u[:, :12, :].sum(axis=1) / (12.0 * denom_ml[None, :])).mean(axis=1)
                Y_val = np.abs(ac_u[:, 12:, :].sum(axis=1) / (12.0 * denom_ml[None, :])).mean(axis=1)

                # Standard split-A periodograms
                XA = rfft(x[:, :12, :], axis=-1)
                W_emp = (np.abs(XA) ** 2) * H2[None, None, :]
                G = np.zeros((m, 12, T), dtype=complex)
                G[:, :, :nf] = W_emp
                ac_s = np.fft.ifft(G, axis=-1)
                E_pow = np.real(ac_s[:, :, 0])
                rho = ac_s[:, :, k_ml] / np.maximum(E_pow[:, :, None], 1e-30)
                Phi = phi_complex(rho)

                w_e = E_pow / np.sum(E_pow, axis=1, keepdims=True)
                AM = gaussian_C1(np.abs(np.sum(w_e[:, :, None] * rho, axis=1))).mean(axis=1)
                AN = gaussian_C1(np.abs(np.mean(rho, axis=1))).mean(axis=1)
                AE = np.abs(np.mean(Phi, axis=1)).mean(axis=1)
                Amag = np.mean(gaussian_C1(np.abs(rho)), axis=1).mean(axis=1)

                for col, arr in [("P", P_val), ("Y", Y_val), ("M", AM), ("N", AN), ("E", AE), ("Mag", Amag)]:
                    store_s[col][s0:s1] = arr

                # Realized-power-normalized epochs x' = x / sqrt(E_pow)
                if regime in ("3_ConstExpectedPower_Bandwidth_Drift", "4_ConstExpectedPower_Freq_Drift"):
                    xA_rn = x[:, :12, :] / np.sqrt(np.maximum(E_pow[:, :, None], 1e-30))
                    XA_rn = rfft(xA_rn, axis=-1)
                    W_rn = (np.abs(XA_rn) ** 2) * H2[None, None, :]
                    G_rn = np.zeros((m, 12, T), dtype=complex)
                    G_rn[:, :, :nf] = W_rn
                    ac_rn = np.fft.ifft(G_rn, axis=-1)
                    E_rn = np.real(ac_rn[:, :, 0])
                    rho_rn = ac_rn[:, :, k_ml] / np.maximum(E_rn[:, :, None], 1e-30)
                    Phi_rn = phi_complex(rho_rn)
                    w_rn = E_rn / np.sum(E_rn, axis=1, keepdims=True)
                    AM_rn = gaussian_C1(np.abs(np.sum(w_rn[:, :, None] * rho_rn, axis=1))).mean(axis=1)
                    AN_rn = gaussian_C1(np.abs(np.mean(rho_rn, axis=1))).mean(axis=1)
                    AE_rn = np.abs(np.mean(Phi_rn, axis=1)).mean(axis=1)
                    Amag_rn = np.mean(gaussian_C1(np.abs(rho_rn)), axis=1).mean(axis=1)
                    max_am_an_realnorm = max(max_am_an_realnorm, float(np.max(np.abs(AM_rn - AN_rn))))
                    for col, arr in [("P", P_val), ("Y", Y_val), ("M", AM_rn), ("N", AN_rn), ("E", AE_rn), ("Mag", Amag_rn)]:
                        store_r[col][s0:s1] = arr

            cohorts_std[cname] = store_s
            if regime in ("3_ConstExpectedPower_Bandwidth_Drift", "4_ConstExpectedPower_Freq_Drift"):
                cohorts_realnorm[cname] = store_r

        def eval_regime(label, coh, max_diff=np.nan):
            tr, te = coh["train"], coh["test"]
            RP = ols_1ch_mse([tr["P"]], tr["Y"], [te["P"]], te["Y"])
            RM = ols_1ch_mse([tr["M"]], tr["Y"], [te["M"]], te["Y"])
            RN = ols_1ch_mse([tr["N"]], tr["Y"], [te["N"]], te["Y"])
            RE = ols_1ch_mse([tr["E"]], tr["Y"], [te["E"]], te["Y"])
            RMag = ols_1ch_mse([tr["Mag"]], tr["Y"], [te["Mag"]], te["Y"])
            RMP = ols_1ch_mse([tr["M"], tr["P"]], tr["Y"], [te["M"], te["P"]], te["Y"])
            RNP = ols_1ch_mse([tr["N"], tr["P"]], tr["Y"], [te["N"], te["P"]], te["Y"])
            REP = ols_1ch_mse([tr["E"], tr["P"]], tr["Y"], [te["E"], te["P"]], te["Y"])
            RMagP = ols_1ch_mse([tr["Mag"], tr["P"]], tr["Y"], [te["Mag"], te["P"]], te["Y"])
            g = lambda a, b: 100.0 * (1.0 - b / a)
            return dict(
                regime=label,
                G_P_to_E=g(RP, RE),
                G_M=g(RM, RMP),
                G_N=g(RN, RNP),
                G_E=g(RE, REP),
                G_mag=g(RMag, RMagP),
                Delta_M_E=g(RM, RMP) - g(RE, REP),
                max_abs_AM_minus_AN=max_diff,
            )

        rows.append(eval_regime(regime, cohorts_std))
        if regime in ("3_ConstExpectedPower_Bandwidth_Drift", "4_ConstExpectedPower_Freq_Drift"):
            rn_name = regime.replace("ConstExpectedPower", "ConstRealizedPower")
            rows.append(eval_regime(rn_name, cohorts_realnorm, max_diff=max_am_an_realnorm))

    df_a = pd.DataFrame(rows)
    for d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_a.to_csv(os.path.join(d, "V48_CONSTANT_POWER_AUDIT.csv"), index=False)
    print(df_a.to_string(index=False), flush=True)


def eval_boot_2ch(data_dict, idx_td_all, idx_do_all):
    n_td = data_dict["tdbrain"]["Y"].shape[0]
    n_do = data_dict["dortmund"]["Y"].shape[0]
    B = idx_td_all.shape[0]
    models = [("P", ["P"]), ("M", ["M"]), ("N", ["N"]), ("E", ["E"]),
              ("MP", ["M", "P"]), ("NP", ["N", "P"]), ("EP", ["E", "P"])]
    keys = ["G_P_to_E", "G_M", "G_N", "G_E", "Delta_M_E"]

    def run_once(idx_td, idx_do):
        im = {"tdbrain": idx_td, "dortmund": idx_do}
        dvals = []
        for tr_ds, te_ds in [("tdbrain", "dortmund"), ("dortmund", "tdbrain")]:
            tr, te = data_dict[tr_ds], data_dict[te_ds]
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
            dvals.append([g("P", "E"), G_M, G_N, G_E, G_M - G_E])
        return np.mean(dvals, axis=0)

    pt = run_once(np.arange(n_td), np.arange(n_do))
    boots = np.empty((B, len(keys)))
    for b in range(B):
        boots[b] = run_once(idx_td_all[b], idx_do_all[b])
    out = {}
    for j, k in enumerate(keys):
        out[k] = (float(pt[j]), float(np.percentile(boots[:, j], 2.5)), float(np.percentile(boots[:, j], 97.5)))
    return out


def _med05_floor(curv, cg):
    floor = float(np.min(curv[cg >= 1.5])) if np.any(cg >= 1.5) else float(np.min(curv))
    c2 = np.maximum(curv - floor, 0.0)
    s = c2.sum()
    if s <= 0:
        return float(cg[0])
    cdf = np.cumsum(c2) / s
    return float(cg[int(np.argmax(cdf >= 0.5))])


def _med05_full(curv, cg):
    s = curv.sum()
    if s <= 0:
        return float(cg[0])
    cdf = np.cumsum(curv) / s
    return float(cg[int(np.argmax(cdf >= 0.5))])


def run_part_b_myrov_09_multirange(B=2000, seed=20264800):
    print("\n=== PART B: Unified 0.5-8, 0.5-12, 0.5-16 cycle Lifetimes & Curve AUC (48 s, shared B=2,000) ===", flush=True)
    raw = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    valid_subs = {ds: sorted(raw[(raw.dataset == ds) & (raw.valid_24)]["subject"].astype(str).unique())
                  for ds in ["tdbrain", "dortmund"]}

    h = morlet_kernel(FS, F0, omega0=OMEGA)
    Lv = T - len(h) + 1  # 1,402 samples
    k = np.rint(CYC * FS / F0).astype(int)
    ok = k < Lv
    k_grid = k[ok]
    cyc_grid = CYC[ok]  # 0.0 .. 16.0 cycles; masked to >= 0.5 below
    denom_v = (Lv - k_grid).astype(float)

    nfft_conv = next_fast_len(T + len(h) - 1)
    H_conv = fft(h, n=nfft_conv)
    nfft_ac = next_fast_len(2 * Lv)
    H_T = np.fft.fft(h, n=T)
    nf = T // 2 + 1
    H2 = np.abs(H_T[:nf]) ** 2

    max_cycs = [8.0, 12.0, 16.0]
    mtypes = ["Myrov09_Plateau", "FullSum09_CDF", "FloorSub_Med05", "FullSum_Med05", "Curve_AUC"]
    store = {
        (mc, mt): {ds: {c: np.empty((len(valid_subs[ds]), 2)) for c in ["P", "Y", "M", "N", "E"]}
                   for ds in ["tdbrain", "dortmund"]}
        for mc in max_cycs for mt in mtypes
    }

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
            cP = np.abs(np.sum(ac_u[:12], axis=0) / (12.0 * denom_v[None, :]))
            cY = np.abs(np.sum(ac_u[12:], axis=0) / (12.0 * denom_v[None, :]))

            XA = rfft(A, axis=-1)
            W_sp = (np.abs(XA) ** 2) * H2[None, None, :]
            G = np.zeros((12, 2, T), dtype=complex)
            G[:, :, :nf] = W_sp
            ac_s = np.fft.ifft(G, axis=-1)
            E_pow = np.real(ac_s[:, :, 0])
            rho = ac_s[:, :, k_grid] / np.maximum(E_pow[:, :, None], 1e-30)
            Phi_ep = phi_complex(rho)

            w_e = E_pow / np.sum(E_pow, axis=0, keepdims=True)
            cM = gaussian_C1(np.abs(np.sum(w_e[:, :, None] * rho, axis=0)))
            cN = gaussian_C1(np.abs(np.mean(rho, axis=0)))
            cE = np.abs(np.mean(Phi_ep, axis=0))

            for mc in max_cycs:
                mask = (cyc_grid >= 0.5 - 1e-9) & (cyc_grid <= mc + 1e-9)
                cg = cyc_grid[mask]
                for ch in [0, 1]:
                    for col, curv in [("P", cP[ch]), ("Y", cY[ch]), ("M", cM[ch]), ("N", cN[ch]), ("E", cE[ch])]:
                        cm = curv[mask]
                        lp, _ = lifetime_from_curve(cm, cg, method="myrov")
                        lf, _ = lifetime_from_curve(cm, cg, method="paper")
                        store[(mc, "Myrov09_Plateau")][ds][col][si, ch] = lp
                        store[(mc, "FullSum09_CDF")][ds][col][si, ch] = lf
                        store[(mc, "FloorSub_Med05")][ds][col][si, ch] = _med05_floor(cm, cg)
                        store[(mc, "FullSum_Med05")][ds][col][si, ch] = _med05_full(cm, cg)
                        store[(mc, "Curve_AUC")][ds][col][si, ch] = float(np.mean(cm))
        print(f"  done {ds} ({time.time() - t0:.1f}s)", flush=True)

    # Single shared paired both-cohort bootstrap across all 15 (range, metric) combinations
    rng = np.random.default_rng(seed)
    n_td = len(valid_subs["tdbrain"])
    n_do = len(valid_subs["dortmund"])
    idx_td_all = rng.integers(0, n_td, (B, n_td))
    idx_do_all = rng.integers(0, n_do, (B, n_do))

    rows = []
    for mc in max_cycs:
        for mt in mtypes:
            res = eval_boot_2ch(store[(mc, mt)], idx_td_all, idx_do_all)
            rows.append(dict(
                max_cycles=mc,
                metric=mt,
                G_P_to_E=100 * res["G_P_to_E"][0],
                G_P_to_E_lo=100 * res["G_P_to_E"][1],
                G_P_to_E_hi=100 * res["G_P_to_E"][2],
                G_M=100 * res["G_M"][0],
                G_N=100 * res["G_N"][0],
                G_E=100 * res["G_E"][0],
                G_E_lo=100 * res["G_E"][1],
                G_E_hi=100 * res["G_E"][2],
                Delta_M_E=100 * res["Delta_M_E"][0],
                Delta_M_E_lo=100 * res["Delta_M_E"][1],
                Delta_M_E_hi=100 * res["Delta_M_E"][2],
            ))
    df_b = pd.DataFrame(rows)
    for d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_b.to_csv(os.path.join(d, "V48_MYROV09_MULTIRANGE.csv"), index=False)
    print(df_b.to_string(index=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part-b-only", action="store_true", help="Run only Part B (unified 0.5-kmax lifetimes & AUC)")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20264800)
    args = ap.parse_args()
    if not args.part_b_only:
        run_part_a_constant_power_controls(N_subj=600)
    run_part_b_myrov_09_multirange(B=args.B, seed=args.seed)
    print("ALL v48 AUDIT FIXES COMPLETED.", flush=True)
