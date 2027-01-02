# -*- coding: utf-8 -*-
"""v63 Whole-Scalp, Frequency-Resolved Generalization Analysis (v22).

Evaluates spectral aggregation mismatch across ALL 24 common 10-20 EEG channels
and 26 frequencies (5-30 Hz, 1-Hz steps) on the exact overlap-free cohorts
(TDBRAIN n = 570, Dortmund n = 606; 48 s first 12 epochs -> 48 s last 12 epochs;
Morlet omega0 = 7.5; short lags 0.5-5.0 cycles at 0.1-cycle resolution).

Uses the exact same single-channel OLS bidirectional out-of-cohort transfer
protocol and paired both-cohort participant bootstrap (B = 1,000, seed = 42).
Includes an automated parity check at O1/O2 10 Hz against V36_SHAPLEY_RAW.csv.
"""
import os
import sys
import json
import time
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
from concurrent.futures import ThreadPoolExecutor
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

TD_BASE = os.environ.get("TDBRAIN_PREPROC_DIR", os.path.join(PROJ_ROOT, "data", "tdbrain_preprocessed"))
DO_BASE = os.environ.get("DORTMUND_PREPROC_DIR", os.path.join(PROJ_ROOT, "data", "dortmund_preprocessed"))

sys.path.insert(0, CODE_DIR)
from pacf_core_v7 import FS, CYCLES_COMMON, morlet_kernel, gaussian_C1

COMMON_CH = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FC3", "FC4", "T7", "C3", "Cz", "C4", "T8",
    "CP3", "CP4", "P7", "P3", "Pz", "P4", "P8",
    "O1", "Oz", "O2",
]
FREQS = np.arange(5, 31, dtype=float)  # 5..30 Hz (26 frequencies)
T = 2000
OMEGA = 7.5
N_EP = 12
B_BOOT = 1000
SEED = 42

# Worker globals (initialized once per worker process)
_KERNELS = None
_F1_LUT = None
_F1_SCALE = 200000.0


def _fast_F1(r):
    """Exact-to-1e-10 vectorized lookup interpolation for F1(r) on r in [0, 1]."""
    x = np.clip(r, 0.0, 1.0) * _F1_SCALE
    i0 = x.astype(np.int32)
    i1 = np.minimum(i0 + 1, 200000)
    frac = x - i0
    return _F1_LUT[i0] + frac * (_F1_LUT[i1] - _F1_LUT[i0])


def _init_worker():
    global _KERNELS, _F1_LUT
    r_grid = np.linspace(0.0, 1.0, 200001, dtype=np.float64)
    _F1_LUT = gaussian_C1(r_grid).astype(np.float64)
    nf = T // 2 + 1
    nfft_conv = 3200  # 2^7 * 5^2 >= T + max(L_h) - 1 = 2000 + 1195 - 1 = 3194
    kernels = []
    for f0 in FREQS:
        h = morlet_kernel(FS, float(f0), omega0=OMEGA)
        Lh = len(h)
        Lv = T - Lh + 1
        H_spec = np.fft.fft(h, n=T)
        H2 = (np.abs(H_spec[:nf]) ** 2).astype(np.float32)
        H_conv = fft(h.astype(np.complex64), n=nfft_conv, workers=1).astype(np.complex64)
        nfft_ac = next_fast_len(2 * Lv)
        k = np.rint(CYCLES_COMMON * FS / float(f0)).astype(int)
        k = k[k < Lv]
        ml = (CYCLES_COMMON[:len(k)] >= 0.5) & (CYCLES_COMMON[:len(k)] <= 5.0)
        k_ml = k[ml]
        denom_ml = (Lv - k_ml).astype(np.float64)
        kernels.append((Lh, Lv, H2, H_conv, nfft_ac, k_ml, denom_ml))
    _KERNELS = kernels


def _process_subject(args):
    epath, ch_names = args
    z = np.load(epath, allow_pickle=False)
    data = z["data"]
    ch = [str(c) for c in z["channels"]]
    idx = [ch.index(c) for c in ch_names]
    # Split A: first 12 epochs; Split B: last 12 epochs (order invariant for pooling)
    A = data[:N_EP, idx, :].astype(np.float32)   # (12, 24, 2000)
    B = data[-N_EP:, idx, :].astype(np.float32)  # (12, 24, 2000)
    AB = np.concatenate([A, B], axis=0)          # (24, 24, 2000)

    n_ch = len(ch_names)
    n_fr = len(FREQS)
    nf = T // 2 + 1
    nfft_conv = 3200

    # Shared FFTs across all 26 frequencies (complex64/float32 for ~10x speedup, <1e-6 parity)
    Pxx_A = (np.abs(rfft(A, axis=-1, workers=1)) ** 2).astype(np.float32)  # (12, 24, 1001)
    Xf_AB = fft(AB, n=nfft_conv, axis=-1, workers=1).astype(np.complex64)  # (24, 24, 3200)

    P_out = np.empty((n_ch, n_fr), dtype=np.float64)
    Y_out = np.empty((n_ch, n_fr), dtype=np.float64)
    AM_out = np.empty((n_ch, n_fr), dtype=np.float64)
    AN_out = np.empty((n_ch, n_fr), dtype=np.float64)
    AE_out = np.empty((n_ch, n_fr), dtype=np.float64)
    cvE_out = np.empty((n_ch, n_fr), dtype=np.float64)
    rEr_out = np.empty((n_ch, n_fr), dtype=np.float64)

    G = np.zeros((N_EP, n_ch, T), dtype=np.complex64)

    for fi, (Lh, Lv, H2, H_conv, nfft_ac, k_ml, denom_ml) in enumerate(_KERNELS):
        # 1. Spectral estimators on Split A
        G[:, :, :nf] = Pxx_A * H2[None, None, :]
        G[:, :, nf:] = 0.0
        ac_s = ifft(G, axis=-1, workers=1)
        E_pow = np.maximum(np.real(ac_s[:, :, 0]).astype(np.float64), 1e-30)  # (12, 24)
        rho = ac_s[:, :, k_ml].astype(np.complex128) / E_pow[:, :, None]      # (12, 24, 46)
        ab = np.abs(rho)
        F1 = _fast_F1(ab)
        pdir = np.where(ab > 1e-15, rho / np.maximum(ab, 1e-15), 0.0)
        Phi = pdir * F1

        w = E_pow / np.sum(E_pow, axis=0, keepdims=True)                      # (12, 24)
        rho_M = np.sum(w[:, :, None] * rho, axis=0)                           # (24, 46)
        rho_N = np.mean(rho, axis=0)                                          # (24, 46)
        AM_out[:, fi] = _fast_F1(np.abs(rho_M)).mean(axis=-1)
        AN_out[:, fi] = _fast_F1(np.abs(rho_N)).mean(axis=-1)
        AE_out[:, fi] = np.abs(np.mean(Phi, axis=0)).mean(axis=-1)

        # Epoch-level CV(E) and corr(E, mean|rho|)
        muE = E_pow.mean(axis=0)
        sdE = E_pow.std(axis=0, ddof=1)
        cvE_out[:, fi] = sdE / np.maximum(muE, 1e-30)
        sharp = ab.mean(axis=-1)  # (12, 24)
        e0 = E_pow - muE[None, :]
        s0 = sharp - sharp.mean(axis=0, keepdims=True)
        num = np.sum(e0 * s0, axis=0)
        den = np.sqrt(np.maximum(np.sum(e0 * e0, axis=0) * np.sum(s0 * s0, axis=0), 1e-30))
        rEr_out[:, fi] = num / den

        # 2. Direct valid pACF on Split A & Split B (pure float32/complex64, no upcast)
        Wsig = ifft(Xf_AB * H_conv[None, None, :], axis=-1, workers=1)[:, :, Lh - 1:Lh - 1 + Lv]
        mag = np.abs(Wsig)
        eps = np.float32(1e-12)
        mask = mag > eps
        mag_safe = np.where(mask, mag, np.float32(1.0))
        Wsig /= mag_safe
        Wsig *= mask
        Fu = fft(Wsig, n=nfft_ac, axis=-1, workers=1)
        ac_u = ifft(Fu * np.conj(Fu), axis=-1, workers=1)[:, :, k_ml].astype(np.complex128)
        den_p = float(N_EP) * denom_ml[None, :]
        P_out[:, fi] = np.abs(ac_u[:N_EP].sum(axis=0) / den_p).mean(axis=-1)
        Y_out[:, fi] = np.abs(ac_u[N_EP:].sum(axis=0) / den_p).mean(axis=-1)

    return P_out, Y_out, AM_out, AN_out, AE_out, cvE_out, rEr_out


def map_tdbrain_paths(valid_subs):
    """Find exact earliest restEC session directory per TDBRAIN participant (matching pdr_extract.py)."""
    recs = []
    for d in sorted(os.listdir(TD_BASE)):
        p = os.path.join(TD_BASE, d)
        qpath = os.path.join(p, "qc.json")
        epath = os.path.join(p, "epo_data.npz")
        if not (os.path.exists(qpath) and os.path.exists(epath)):
            continue
        j = json.load(open(qpath, encoding="utf-8"))
        sub = str(j.get("subject"))
        ses = str(j.get("session", ""))
        ses_num = int(ses.split("-")[1]) if "ses-" in ses else 999
        recs.append((sub, ses_num, epath))
    recs.sort(key=lambda x: (x[0], x[1]))
    pmap = {}
    for sub, _, epath in recs:
        if sub not in pmap:
            pmap[sub] = epath
    return [pmap[s] for s in valid_subs]


def map_dortmund_paths(valid_subs):
    return [os.path.join(DO_BASE, s, "epo_data.npz") for s in valid_subs]


def vec_ols_1pred_mse(Xtr, Ytr, Xte, Yte):
    """Vectorized 1-predictor OLS across M = 624 cells simultaneously.
    Xtr, Ytr: (Ntr, M); Xte, Yte: (Nte, M). Returns test MSE (M,) and Q^2 (M,).
    """
    mx = Xtr.mean(axis=0)
    my = Ytr.mean(axis=0)
    dx = Xtr - mx
    dy = Ytr - my
    vx = np.maximum(np.sum(dx * dx, axis=0), 1e-30)
    b1 = np.sum(dx * dy, axis=0) / vx
    b0 = my - b1 * mx
    pred = b0 + b1 * Xte
    mse = np.mean((Yte - pred) ** 2, axis=0)
    base = np.mean((Yte - my) ** 2, axis=0)
    q2 = 1.0 - mse / np.maximum(base, 1e-30)
    return mse, q2


def vec_ols_2pred_mse(X1tr, X2tr, Ytr, X1te, X2te, Yte):
    """Vectorized 2-predictor OLS across M = 624 cells simultaneously using closed-form 2x2 centered solve."""
    m1 = X1tr.mean(axis=0)
    m2 = X2tr.mean(axis=0)
    my = Ytr.mean(axis=0)
    d1 = X1tr - m1
    d2 = X2tr - m2
    dy = Ytr - my
    s11 = np.sum(d1 * d1, axis=0)
    s22 = np.sum(d2 * d2, axis=0)
    s12 = np.sum(d1 * d2, axis=0)
    s1y = np.sum(d1 * dy, axis=0)
    s2y = np.sum(d2 * dy, axis=0)
    det = np.maximum(s11 * s22 - s12 * s12, 1e-30)
    b1 = (s22 * s1y - s12 * s2y) / det
    b2 = (s11 * s2y - s12 * s1y) / det
    b0 = my - b1 * m1 - b2 * m2
    pred = b0 + b1 * X1te + b2 * X2te
    return np.mean((Yte - pred) ** 2, axis=0)


def eval_all_cells(tr, te):
    """Evaluate P, M, N, E, MP, NP, EP across all 624 cells in one vectorized pass."""
    Ytr, Yte = tr["Y"], te["Y"]
    mseP, q2P = vec_ols_1pred_mse(tr["P"], Ytr, te["P"], Yte)
    mseM, q2M = vec_ols_1pred_mse(tr["M"], Ytr, te["M"], Yte)
    mseN, q2N = vec_ols_1pred_mse(tr["N"], Ytr, te["N"], Yte)
    mseE, q2E = vec_ols_1pred_mse(tr["E"], Ytr, te["E"], Yte)
    mseMP = vec_ols_2pred_mse(tr["M"], tr["P"], Ytr, te["M"], te["P"], Yte)
    mseNP = vec_ols_2pred_mse(tr["N"], tr["P"], Ytr, te["N"], te["P"], Yte)
    mseEP = vec_ols_2pred_mse(tr["E"], tr["P"], Ytr, te["E"], te["P"], Yte)
    return dict(
        Q2_P=q2P, Q2_M=q2M, Q2_N=q2N, Q2_E=q2E,
        G_M=100.0 * (1.0 - mseMP / mseM),
        G_N=100.0 * (1.0 - mseNP / mseN),
        G_E=100.0 * (1.0 - mseEP / mseE),
        G_P2E=100.0 * (1.0 - mseE / mseP),
        Delta_G=100.0 * ((1.0 - mseMP / mseM) - (1.0 - mseEP / mseE)),
    )


def main():
    t0 = time.time()
    raw = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    raw = raw[raw.valid_24].copy()
    td_subs = sorted(raw[raw.dataset == "tdbrain"]["subject"].astype(str).unique())
    do_subs = sorted(raw[raw.dataset == "dortmund"]["subject"].astype(str).unique())
    n_td, n_do = len(td_subs), len(do_subs)
    print(f"Target cohorts: TDBRAIN n={n_td}, Dortmund n={n_do}; {len(COMMON_CH)} channels x {len(FREQS)} freqs (5-30 Hz)", flush=True)

    td_paths = map_tdbrain_paths(td_subs)
    do_paths = map_dortmund_paths(do_subs)

    cache_path = os.path.join(RES_V13, "V63_WHOLE_SCALP_RAW_CACHE.npz")
    if os.path.exists(cache_path):
        print(f"Loading cached arrays from {cache_path}...", flush=True)
        cz = np.load(cache_path)
        data_out = {k: cz[k] for k in cz.files}
    else:
        _init_worker()
        n_workers = max(1, min(8, os.cpu_count() or 4))
        print(f"Extracting 24 ch x 26 freqs with {n_workers} worker threads...", flush=True)
        data_out = {}
        for ds, paths in [("td", td_paths), ("do", do_paths)]:
            t1 = time.time()
            tasks = [(p, COMMON_CH) for p in paths]
            N = len(tasks)
            P_a = np.empty((N, len(COMMON_CH), len(FREQS)), dtype=np.float32)
            Y_a = np.empty_like(P_a)
            M_a = np.empty_like(P_a)
            N_a = np.empty_like(P_a)
            E_a = np.empty_like(P_a)
            cv_a = np.empty_like(P_a)
            rr_a = np.empty_like(P_a)
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for i, res in enumerate(ex.map(_process_subject, tasks)):
                    P_a[i], Y_a[i], M_a[i], N_a[i], E_a[i], cv_a[i], rr_a[i] = res
                    if (i + 1) % 50 == 0 or (i + 1) == N:
                        print(f"  [{ds}] {i+1}/{N} ({time.time() - t1:.1f}s)", flush=True)
            data_out[f"{ds}_P"] = P_a
            data_out[f"{ds}_Y"] = Y_a
            data_out[f"{ds}_M"] = M_a
            data_out[f"{ds}_N"] = N_a
            data_out[f"{ds}_E"] = E_a
            data_out[f"{ds}_cvE"] = cv_a
            data_out[f"{ds}_rEr"] = rr_a
        np.savez_compressed(cache_path, **data_out)
        print(f"Saved cache {cache_path} ({os.path.getsize(cache_path)/1e6:.2f} MB)", flush=True)

    # Parity check against V36_SHAPLEY_RAW.csv at O1/O2 10 Hz (48 s)!
    v36 = pd.read_csv(os.path.join(RES_V13, "V36_SHAPLEY_RAW.csv"))
    v36_48 = v36[v36.duration_s == 48]
    fi10 = int(np.where(FREQS == 10.0)[0][0])
    for ds, subs in [("td", td_subs), ("do", do_subs)]:
        ds_full = "tdbrain" if ds == "td" else "dortmund"
        for ch_name in ["O1", "O2"]:
            ci = COMMON_CH.index(ch_name)
            sub_ref = v36_48[(v36_48.dataset == ds_full) & (v36_48.channel == ch_name)].set_index("subject").loc[subs]
            err_P = np.max(np.abs(data_out[f"{ds}_P"][:, ci, fi10] - sub_ref["P_n"].to_numpy()))
            err_M = np.max(np.abs(data_out[f"{ds}_M"][:, ci, fi10] - sub_ref["A_M"].to_numpy()))
            err_E = np.max(np.abs(data_out[f"{ds}_E"][:, ci, fi10] - sub_ref["A_E"].to_numpy()))
            print(f"Parity check {ds_full} {ch_name} 10 Hz: max|dP|={err_P:.2e}, max|dM|={err_M:.2e}, max|dE|={err_E:.2e}", flush=True)

    # Reshape to (N, 624) float64 for vectorized OLS & bootstrap
    n_ch, n_fr = len(COMMON_CH), len(FREQS)
    M_cells = n_ch * n_fr
    td_flat = {k: data_out[f"td_{k}"].reshape(n_td, M_cells).astype(np.float64) for k in ["P", "Y", "M", "N", "E"]}
    do_flat = {k: data_out[f"do_{k}"].reshape(n_do, M_cells).astype(np.float64) for k in ["P", "Y", "M", "N", "E"]}

    d1 = eval_all_cells(td_flat, do_flat)  # TD -> DO
    d2 = eval_all_cells(do_flat, td_flat)  # DO -> TD
    pt = {k: 0.5 * (d1[k] + d2[k]) for k in d1}

    # Vectorized paired both-cohort bootstrap (B = 1,000, seed = 42)
    print(f"Running vectorized {B_BOOT}-draw bootstrap across {M_cells} cells...", flush=True)
    t_b = time.time()
    rng = np.random.default_rng(SEED)
    b_dG = np.empty((B_BOOT, M_cells), dtype=np.float32)
    b_GM = np.empty((B_BOOT, M_cells), dtype=np.float32)
    b_GE = np.empty((B_BOOT, M_cells), dtype=np.float32)
    b_GP2E = np.empty((B_BOOT, M_cells), dtype=np.float32)
    for b in range(B_BOOT):
        it = rng.integers(0, n_td, size=n_td)
        id_ = rng.integers(0, n_do, size=n_do)
        tr_td = {k: td_flat[k][it] for k in td_flat}
        tr_do = {k: do_flat[k][id_] for k in do_flat}
        r1 = eval_all_cells(tr_td, tr_do)
        r2 = eval_all_cells(tr_do, tr_td)
        b_dG[b] = 0.5 * (r1["Delta_G"] + r2["Delta_G"])
        b_GM[b] = 0.5 * (r1["G_M"] + r2["G_M"])
        b_GE[b] = 0.5 * (r1["G_E"] + r2["G_E"])
        b_GP2E[b] = 0.5 * (r1["G_P2E"] + r2["G_P2E"])
    print(f"Bootstrap finished in {time.time() - t_b:.1f}s", flush=True)

    dG_lo, dG_hi = np.percentile(b_dG, [2.5, 97.5], axis=0)
    GM_lo, GM_hi = np.percentile(b_GM, [2.5, 97.5], axis=0)
    GE_lo, GE_hi = np.percentile(b_GE, [2.5, 97.5], axis=0)
    GP_lo, GP_hi = np.percentile(b_GP2E, [2.5, 97.5], axis=0)

    cvE_td = data_out["td_cvE"].mean(axis=0).reshape(M_cells)
    cvE_do = data_out["do_cvE"].mean(axis=0).reshape(M_cells)
    rEr_td = data_out["td_rEr"].mean(axis=0).reshape(M_cells)
    rEr_do = data_out["do_rEr"].mean(axis=0).reshape(M_cells)

    rows = []
    for ci, ch in enumerate(COMMON_CH):
        for fi, f0 in enumerate(FREQS):
            idx = ci * n_fr + fi
            rows.append(dict(
                channel=ch, freq_hz=int(f0),
                Q2_P=pt["Q2_P"][idx], Q2_M=pt["Q2_M"][idx], Q2_N=pt["Q2_N"][idx], Q2_E=pt["Q2_E"][idx],
                G_M=pt["G_M"][idx], G_M_lo=GM_lo[idx], G_M_hi=GM_hi[idx],
                G_N=pt["G_N"][idx],
                G_E=pt["G_E"][idx], G_E_lo=GE_lo[idx], G_E_hi=GE_hi[idx],
                G_P2E=pt["G_P2E"][idx], G_P2E_lo=GP_lo[idx], G_P2E_hi=GP_hi[idx],
                Delta_G=pt["Delta_G"][idx], Delta_G_lo=dG_lo[idx], Delta_G_hi=dG_hi[idx],
                Delta_G_TD2DO=d1["Delta_G"][idx], Delta_G_DO2TD=d2["Delta_G"][idx],
                G_M_TD2DO=d1["G_M"][idx], G_M_DO2TD=d2["G_M"][idx],
                G_E_TD2DO=d1["G_E"][idx], G_E_DO2TD=d2["G_E"][idx],
                cvE_mean=0.5 * (cvE_td[idx] + cvE_do[idx]),
                rEr_mean=0.5 * (rEr_td[idx] + rEr_do[idx]),
            ))
    df_all = pd.DataFrame(rows)
    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_all.to_csv(os.path.join(out_d, "V63_WHOLE_SCALP_FREQ_SUMMARY.csv"), index=False)

    # Frequency summary across all 24 channels
    f_rows = []
    for fi, f0 in enumerate(FREQS):
        sub = df_all[df_all.freq_hz == int(f0)]
        r_dir = float(np.corrcoef(sub["Delta_G_TD2DO"], sub["Delta_G_DO2TD"])[0, 1])
        # Bootstrap CI of 24-ch mean Delta_G at this frequency
        c_idxs = [ci * n_fr + fi for ci in range(n_ch)]
        mean_dG_b = b_dG[:, c_idxs].mean(axis=1)
        mean_GE_b = b_GE[:, c_idxs].mean(axis=1)
        mean_GP_b = b_GP2E[:, c_idxs].mean(axis=1)
        f_rows.append(dict(
            freq_hz=int(f0),
            mean_Q2_E=sub["Q2_E"].mean(),
            mean_G_M=sub["G_M"].mean(),
            mean_G_N=sub["G_N"].mean(),
            mean_G_E=sub["G_E"].mean(),
            mean_G_E_lo=float(np.percentile(mean_GE_b, 2.5)),
            mean_G_E_hi=float(np.percentile(mean_GE_b, 97.5)),
            mean_G_P2E=sub["G_P2E"].mean(),
            mean_G_P2E_lo=float(np.percentile(mean_GP_b, 2.5)),
            mean_G_P2E_hi=float(np.percentile(mean_GP_b, 97.5)),
            mean_Delta_G=sub["Delta_G"].mean(),
            mean_Delta_G_lo=float(np.percentile(mean_dG_b, 2.5)),
            mean_Delta_G_hi=float(np.percentile(mean_dG_b, 97.5)),
            median_Delta_G=sub["Delta_G"].median(),
            q25_Delta_G=sub["Delta_G"].quantile(0.25),
            q75_Delta_G=sub["Delta_G"].quantile(0.75),
            max_Delta_G=sub["Delta_G"].max(),
            max_ch=sub.loc[sub["Delta_G"].idxmax(), "channel"],
            frac_dG_pos=float((sub["Delta_G"] > 0).mean()),
            frac_dG_ci_gt0=float((sub["Delta_G_lo"] > 0).mean()),
            r_dir_repro=r_dir,
            mean_cvE=sub["cvE_mean"].mean(),
            mean_rEr=sub["rEr_mean"].mean(),
        ))
    df_f = pd.DataFrame(f_rows)
    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_f.to_csv(os.path.join(out_d, "V63_WHOLE_SCALP_BY_FREQ.csv"), index=False)

    # Grand summary across all 624 cells
    r_all_dir = float(np.corrcoef(df_all["Delta_G_TD2DO"], df_all["Delta_G_DO2TD"])[0, 1])
    r_q2_dg = float(np.corrcoef(df_all["Q2_E"], df_all["Delta_G"])[0, 1])
    r_cve_dg = float(np.corrcoef(df_all["cvE_mean"], df_all["Delta_G"])[0, 1])
    r_rer_dg = float(np.corrcoef(df_all["rEr_mean"], df_all["Delta_G"])[0, 1])
    grand_dG_b = b_dG.mean(axis=1)
    grand_GE_b = b_GE.mean(axis=1)
    grand_GP_b = b_GP2E.mean(axis=1)

    print("\n================ WHOLE-SCALP 5-30 Hz GRAND SUMMARY (24 ch x 26 freqs = 624 cells) ================")
    print(f"Grand mean G_M     = {df_all['G_M'].mean():+.2f}%  |  median = {df_all['G_M'].median():+.2f}%")
    print(f"Grand mean G_N     = {df_all['G_N'].mean():+.2f}%  |  median = {df_all['G_N'].median():+.2f}%")
    print(f"Grand mean G_E     = {df_all['G_E'].mean():+.2f}% [{np.percentile(grand_GE_b, 2.5):+.2f}, {np.percentile(grand_GE_b, 97.5):+.2f}]  |  median = {df_all['G_E'].median():+.2f}%")
    print(f"Grand mean Delta_G = {df_all['Delta_G'].mean():+.2f} pp [{np.percentile(grand_dG_b, 2.5):+.2f}, {np.percentile(grand_dG_b, 97.5):+.2f}]  |  median = {df_all['Delta_G'].median():+.2f} pp")
    print(f"Grand mean G_P->E  = {df_all['G_P2E'].mean():+.2f}% [{np.percentile(grand_GP_b, 2.5):+.2f}, {np.percentile(grand_GP_b, 97.5):+.2f}]")
    print(f"Cells with Delta_G > 0: {(df_all['Delta_G'] > 0).sum()}/624 ({100*(df_all['Delta_G'] > 0).mean():.1f}%);  95% CI > 0: {(df_all['Delta_G_lo'] > 0).sum()}/624 ({100*(df_all['Delta_G_lo'] > 0).mean():.1f}%)")
    print(f"Cells with G_P->E > 0 : {(df_all['G_P2E'] > 0).sum()}/624 ({100*(df_all['G_P2E'] > 0).mean():.1f}%);  95% CI > 0: {(df_all['G_P2E_lo'] > 0).sum()}/624 ({100*(df_all['G_P2E_lo'] > 0).mean():.1f}%)")
    print(f"Cross-cohort directional reproducibility r(TD->DO, DO->TD) across 624 cells: r = {r_all_dir:.3f}")
    print(f"Spatial-spectral correlates of Delta_G: r(Q2_E)={r_q2_dg:.3f}, r(CV_E)={r_cve_dg:.3f}, r(corr(E,|rho|))={r_rer_dg:.3f}")

    print("\nBand summaries (mean across channels & freqs in band, with bootstrap 95% CIs):")
    band_rows = []
    for bname, flo, fhi in [
        ("Theta (5-7 Hz)", 5, 7),
        ("Alpha (8-12 Hz)", 8, 12),
        ("Low Beta (13-20 Hz)", 13, 20),
        ("High Beta (21-30 Hz)", 21, 30),
        ("All (5-30 Hz)", 5, 30),
    ]:
        sub = df_all[(df_all.freq_hz >= flo) & (df_all.freq_hz <= fhi)]
        idxs = [ci * n_fr + fi for ci in range(n_ch) for fi, f0 in enumerate(FREQS) if flo <= f0 <= fhi]
        b_gm = b_GM[:, idxs].mean(axis=1)
        b_ge = b_GE[:, idxs].mean(axis=1)
        b_dg = b_dG[:, idxs].mean(axis=1)
        b_gp = b_GP2E[:, idxs].mean(axis=1)
        r_bdir = float(np.corrcoef(sub["Delta_G_TD2DO"], sub["Delta_G_DO2TD"])[0, 1])
        band_rows.append(dict(
            band=bname, n_cells=len(idxs),
            Q2_E=sub["Q2_E"].mean(),
            G_M=sub["G_M"].mean(), G_M_lo=float(np.percentile(b_gm, 2.5)), G_M_hi=float(np.percentile(b_gm, 97.5)),
            G_N=sub["G_N"].mean(),
            G_E=sub["G_E"].mean(), G_E_lo=float(np.percentile(b_ge, 2.5)), G_E_hi=float(np.percentile(b_ge, 97.5)),
            Delta_G=sub["Delta_G"].mean(), Delta_G_lo=float(np.percentile(b_dg, 2.5)), Delta_G_hi=float(np.percentile(b_dg, 97.5)),
            G_P2E=sub["G_P2E"].mean(), G_P2E_lo=float(np.percentile(b_gp, 2.5)), G_P2E_hi=float(np.percentile(b_gp, 97.5)),
            frac_dG_pos=float((sub["Delta_G"] > 0).mean()),
            frac_dG_ci_gt0=float((sub["Delta_G_lo"] > 0).mean()),
            r_dir=r_bdir,
        ))
        print(f"  {bname:20s}: Q2_E={sub['Q2_E'].mean():.3f}, G_M={sub['G_M'].mean():+5.2f} [{np.percentile(b_gm,2.5):+5.2f},{np.percentile(b_gm,97.5):+5.2f}]%, "
              f"G_N={sub['G_N'].mean():+5.2f}%, G_E={sub['G_E'].mean():+5.2f} [{np.percentile(b_ge,2.5):+5.2f},{np.percentile(b_ge,97.5):+5.2f}]%, "
              f"dG={sub['Delta_G'].mean():+5.2f} [{np.percentile(b_dg,2.5):+5.2f},{np.percentile(b_dg,97.5):+5.2f}] pp "
              f"(pos {100*(sub['Delta_G']>0).mean():.1f}%, CI>0 {100*(sub['Delta_G_lo']>0).mean():.1f}%), "
              f"G_P->E={sub['G_P2E'].mean():+5.2f} [{np.percentile(b_gp,2.5):+5.2f},{np.percentile(b_gp,97.5):+5.2f}]%, r_dir={r_bdir:.3f}")
    df_band = pd.DataFrame(band_rows)
    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        df_band.to_csv(os.path.join(out_d, "V63_WHOLE_SCALP_BAND_SUMMARY.csv"), index=False)

    print("\nRegional summaries (all 5-30 Hz and Alpha 8-12 Hz):")
    regions = {
        "Frontal": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC3", "FC4"],
        "Central/Sensorimotor": ["C3", "Cz", "C4", "CP3", "CP4"],
        "Temporal": ["T7", "T8", "P7", "P8"],
        "Parietal": ["P3", "Pz", "P4"],
        "Occipital": ["O1", "Oz", "O2"],
    }
    for rname, chs in regions.items():
        sub_all = df_all[df_all.channel.isin(chs)]
        sub_alp = sub_all[(sub_all.freq_hz >= 8) & (sub_all.freq_hz <= 12)]
        sub_bet = sub_all[(sub_all.freq_hz >= 13) & (sub_all.freq_hz <= 30)]
        print(f"  {rname:22s}: All dG={sub_all['Delta_G'].mean():+5.2f} pp (G_M={sub_all['G_M'].mean():+5.2f}%, G_E={sub_all['G_E'].mean():+5.2f}%) | "
              f"Alpha dG={sub_alp['Delta_G'].mean():+5.2f} pp (G_M={sub_alp['G_M'].mean():+5.2f}%, G_E={sub_alp['G_E'].mean():+5.2f}%) | "
              f"Beta dG={sub_bet['Delta_G'].mean():+5.2f} pp (G_M={sub_bet['G_M'].mean():+5.2f}%, G_E={sub_bet['G_E'].mean():+5.2f}%)")

    print("\nPer-frequency highlights (6, 8, 9, 10, 11, 12, 15, 20, 25, 30 Hz):")
    for f0 in [6, 8, 9, 10, 11, 12, 15, 20, 25, 30]:
        r = df_f[df_f.freq_hz == f0].iloc[0]
        print(f"  {f0:2d} Hz: Q2_E={r['mean_Q2_E']:.3f}, G_M={r['mean_G_M']:+5.2f}%, G_E={r['mean_G_E']:+5.2f}%, "
              f"dG={r['mean_Delta_G']:+5.2f} [{r['mean_Delta_G_lo']:+5.2f},{r['mean_Delta_G_hi']:+5.2f}] pp "
              f"(max {r['max_Delta_G']:+.2f} at {r['max_ch']}, pos {100*r['frac_dG_pos']:.0f}%), G_P->E={r['mean_G_P2E']:+5.2f}%, r_dir={r['r_dir_repro']:.3f}")

    print(f"\nDONE in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
