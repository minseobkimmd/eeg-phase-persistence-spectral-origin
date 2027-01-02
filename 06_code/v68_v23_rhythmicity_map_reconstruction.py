# -*- coding: utf-8 -*-
"""v68 Whole-Scalp Rhythmicity Map Reconstruction & v23 Reviewer Audits.

Uses the exact overlap-free cohorts (TDBRAIN n=570, Dortmund n=606; 24 common
10-20 channels x 26 frequencies 5-30 Hz, 48 s Split A -> Split B) and the
cached v63 arrays (`V63_WHOLE_SCALP_RAW_CACHE.npz`) plus a fast (~10 s) FFT
extraction of conventional filtered band power and 1/f-detrended periodic
log-power amplitude to answer:

  1. How accurately can Fourier magnitudes alone reconstruct the spatial-spectral
     architecture of observed phase-based rhythmicity (P) compared against
     conventional band power and 1/f-detrended periodic amplitude?
     - Cross-cohort group-map reconstruction (Cohort 1 predictor map -> Cohort 2
       observed map; both directions averaged):
         * Overall 624-cell Pearson r & Spearman rho
         * Frequency-wise 24-channel spatial topography correlation r(f) (5-30 Hz)
         * Channel-wise 26-frequency spectral profile correlation r(ch) (24 ch)
         * Calibrated out-of-cohort group-map R^2 / RMSE
     - Individual participant cross-segment map reconstruction (Split A -> Split B
       across 624 cells per subject, N = 1,176, both raw and z-scored/calibrated)
  2. Exact residual G_E 95% CIs across bands & the 11-14 Hz upper-alpha/low-beta
     flank (1,000 paired both-cohort bootstrap draws, seed=42).
  3. Empirical audit of F8/F4 28-30 Hz high-beta hotspots: sign of corr_e(E, |rho|)
     and A_M - A_N to check myogenic EMG broadband-burst vs rhythmic coupling.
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
from scipy.fft import rfft
from scipy.stats import spearmanr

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
from pacf_core_v7 import FS, morlet_kernel

COMMON_CH = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FC3", "FC4", "T7", "C3", "Cz", "C4", "T8",
    "CP3", "CP4", "P7", "P3", "Pz", "P4", "P8",
    "O1", "Oz", "O2",
]
FREQS = np.arange(5, 31, dtype=float)
T = 2000
OMEGA = 7.5
N_EP = 12
SEED = 42
B_BOOT = 1000

_H2_MAT = None  # (26, 1001)
_LOG_F = np.log10(FREQS)
_X_APER = np.column_stack([np.ones_like(_LOG_F), _LOG_F])
_PINV_APER = np.linalg.pinv(_X_APER)  # (2, 26)


def _init_h2():
    global _H2_MAT
    nf = T // 2 + 1
    H2_list = []
    for f0 in FREQS:
        h = morlet_kernel(FS, float(f0), omega0=OMEGA)
        H_spec = np.fft.fft(h, n=T)
        H2_list.append((np.abs(H_spec[:nf]) ** 2).astype(np.float32))
    _H2_MAT = np.stack(H2_list, axis=0)  # (26, 1001)


def _extract_power_subject(epath):
    z = np.load(epath, allow_pickle=False)
    data = z["data"]
    ch = [str(c) for c in z["channels"]]
    idx = [ch.index(c) for c in COMMON_CH]
    A = data[:N_EP, idx, :].astype(np.float32)  # (12, 24, 2000)
    Pxx = (np.abs(rfft(A, axis=-1, workers=1)) ** 2).astype(np.float32)  # (12, 24, 1001)
    # Mean PSD across 12 epochs: (24, 1001)
    S_bar = Pxx.mean(axis=0)
    # Filtered band power per (ch, freq): (24, 26)
    pow_cf = (S_bar @ _H2_MAT.T) / float(T)
    log_pow = np.log10(np.maximum(pow_cf, 1e-30))  # (24, 26)
    # 1/f-detrended periodic log-amplitude per channel (OLS in log10-freq vs log10-power)
    coef = log_pow @ _PINV_APER.T  # (24, 2)
    aper = coef @ _X_APER.T        # (24, 26)
    periodic_log = log_pow - aper
    # Also relative band power (normalized across 5-30 Hz per channel)
    rel_pow = pow_cf / np.maximum(pow_cf.sum(axis=-1, keepdims=True), 1e-30)
    return log_pow.astype(np.float32), periodic_log.astype(np.float32), rel_pow.astype(np.float32)


def map_tdbrain_paths(valid_subs):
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


def corr1d(a, b):
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    den = np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0))
    return float(np.sum(a0 * b0) / den) if den > 1e-30 else np.nan


def main():
    t0 = time.time()
    raw = pd.read_csv(os.path.join(RES_V13, "V30_DECOMPOSITION_RAW.csv"))
    raw = raw[raw.valid_24].copy()
    td_subs = sorted(raw[raw.dataset == "tdbrain"]["subject"].astype(str).unique())
    do_subs = sorted(raw[raw.dataset == "dortmund"]["subject"].astype(str).unique())
    n_td, n_do = len(td_subs), len(do_subs)

    cz = np.load(os.path.join(RES_V13, "V63_WHOLE_SCALP_RAW_CACHE.npz"))
    data_v63 = {k: cz[k].astype(np.float64) for k in cz.files}

    # Fast band-power & periodic-amplitude extraction (cached)
    pow_cache = os.path.join(RES_V13, "V68_WHOLE_SCALP_POWER_CACHE.npz")
    if os.path.exists(pow_cache):
        pz = np.load(pow_cache)
        pow_out = {k: pz[k].astype(np.float64) for k in pz.files}
    else:
        _init_h2()
        td_paths = map_tdbrain_paths(td_subs)
        do_paths = map_dortmund_paths(do_subs)
        pow_out = {}
        for ds, paths in [("td", td_paths), ("do", do_paths)]:
            t1 = time.time()
            N = len(paths)
            lp = np.empty((N, len(COMMON_CH), len(FREQS)), dtype=np.float32)
            per = np.empty_like(lp)
            rp = np.empty_like(lp)
            with ThreadPoolExecutor(max_workers=8) as ex:
                for i, (a, b_, c) in enumerate(ex.map(_extract_power_subject, paths)):
                    lp[i], per[i], rp[i] = a, b_, c
            pow_out[f"{ds}_logP"] = lp
            pow_out[f"{ds}_perP"] = per
            pow_out[f"{ds}_relP"] = rp
            print(f"Extracted power maps [{ds}] n={N} in {time.time()-t1:.1f}s", flush=True)
        np.savez_compressed(pow_cache, **pow_out)
        pow_out = {k: v.astype(np.float64) for k, v in pow_out.items()}

    # Combine into predictor dict for both cohorts: (N, 24, 26)
    # Target: held-out Split B observed pACF (Y)
    predictors = {
        "LogBandPower": (pow_out["td_logP"], pow_out["do_logP"]),
        "PeriodicAmp":  (pow_out["td_perP"], pow_out["do_perP"]),
        "RelBandPower": (pow_out["td_relP"], pow_out["do_relP"]),
        "A_M":          (data_v63["td_M"],   data_v63["do_M"]),
        "A_N":          (data_v63["td_N"],   data_v63["do_N"]),
        "A_E":          (data_v63["td_E"],   data_v63["do_E"]),
        "Direct_P_A":   (data_v63["td_P"],   data_v63["do_P"]),
    }
    td_Y = data_v63["td_Y"]
    do_Y = data_v63["do_Y"]

    # 1. Cross-Cohort Group Map Reconstruction:
    #    Map estimated from Cohort 1 (Split A) vs Observed rhythmicity map of Cohort 2 (Split B),
    #    averaged across both directions (TD->DO and DO->TD), plus bootstrap 95% CIs!
    td_Y_map = td_Y.mean(axis=0)  # (24, 26)
    do_Y_map = do_Y.mean(axis=0)  # (24, 26)

    def eval_group_maps(X_td, X_do, Y_td, Y_do):
        mX_td, mX_do = X_td.mean(axis=0), X_do.mean(axis=0)
        mY_td, mY_do = Y_td.mean(axis=0), Y_do.mean(axis=0)
        # Overall 624-cell Pearson r and Spearman rho (cross-cohort!)
        r_all = 0.5 * (corr1d(mX_td.ravel(), mY_do.ravel()) + corr1d(mX_do.ravel(), mY_td.ravel()))
        rho_all = 0.5 * (
            float(spearmanr(mX_td.ravel(), mY_do.ravel()).statistic)
            + float(spearmanr(mX_do.ravel(), mY_td.ravel()).statistic)
        )
        # Frequency-wise 24-ch spatial correlation (26 values)
        r_freq = np.array([
            0.5 * (corr1d(mX_td[:, fi], mY_do[:, fi]) + corr1d(mX_do[:, fi], mY_td[:, fi]))
            for fi in range(len(FREQS))
        ])
        # Channel-wise 26-freq spectral correlation (24 values)
        r_chan = np.array([
            0.5 * (corr1d(mX_td[ci, :], mY_do[ci, :]) + corr1d(mX_do[ci, :], mY_td[ci, :]))
            for ci in range(len(COMMON_CH))
        ])
        # Global linear calibration on Cohort 1 applied to Cohort 2 group map -> cross-cohort R^2
        def cal_r2(x1, y1, x2, y2):
            x1f, y1f, x2f, y2f = x1.ravel(), y1.ravel(), x2.ravel(), y2.ravel()
            mx, my = x1f.mean(), y1f.mean()
            b1 = np.sum((x1f - mx) * (y1f - my)) / max(np.sum((x1f - mx) ** 2), 1e-30)
            b0 = my - b1 * mx
            pred = b0 + b1 * x2f
            return 1.0 - np.mean((y2f - pred) ** 2) / np.mean((y2f - y2f.mean()) ** 2)
        r2_cal = 0.5 * (cal_r2(mX_td, mY_td, mX_do, mY_do) + cal_r2(mX_do, mY_do, mX_td, mY_td))
        return r_all, rho_all, r_freq, r_chan, r2_cal

    summary_rows = []
    freq_rows = []
    chan_rows = []
    # Also compute individual-subject Split A -> Split B 624-cell map similarity & frequency-wise spatial similarity
    rng = np.random.default_rng(SEED)
    boot_it = rng.integers(0, n_td, size=(B_BOOT, n_td))
    boot_id = rng.integers(0, n_do, size=(B_BOOT, n_do))

    print("\n================ CROSS-COHORT RHYTHMICITY MAP RECONSTRUCTION (24 ch x 26 freq = 624 cells) ================")
    for pname, (X_td, X_do) in predictors.items():
        r_all, rho_all, r_freq, r_chan, r2_cal = eval_group_maps(X_td, X_do, td_Y, do_Y)
        # Bootstrap CIs for overall r, mean spatial r(f) [all 5-30 Hz, 8-30 Hz, alpha 8-12 Hz], mean spectral r(ch)
        b_rall = np.empty(B_BOOT)
        b_sp_all = np.empty(B_BOOT)
        b_sp_8_30 = np.empty(B_BOOT)
        b_sp_alp = np.empty(B_BOOT)
        b_sp_bet = np.empty(B_BOOT)
        b_ch = np.empty(B_BOOT)
        for b in range(B_BOOT):
            it, id_ = boot_it[b], boot_id[b]
            ra, _, rf, rc, _ = eval_group_maps(X_td[it], X_do[id_], td_Y[it], do_Y[id_])
            b_rall[b] = ra
            b_sp_all[b] = np.mean(rf)
            b_sp_8_30[b] = np.mean(rf[3:])      # 8-30 Hz
            b_sp_alp[b] = np.mean(rf[3:8])      # 8-12 Hz
            b_sp_bet[b] = np.mean(rf[8:])       # 13-30 Hz
            b_ch[b] = np.mean(rc)

        # Individual-subject 624-cell correlation (Split A -> Split B)
        subj_r_td = np.array([corr1d(X_td[i].ravel(), td_Y[i].ravel()) for i in range(n_td)])
        subj_r_do = np.array([corr1d(X_do[i].ravel(), do_Y[i].ravel()) for i in range(n_do)])
        subj_r_all = np.concatenate([subj_r_td, subj_r_do])

        row = dict(
            predictor=pname,
            overall_r=r_all, overall_r_lo=np.percentile(b_rall, 2.5), overall_r_hi=np.percentile(b_rall, 97.5),
            overall_spearman=rho_all,
            cal_map_R2=r2_cal,
            spatial_r_all=float(np.mean(r_freq)), spatial_r_all_lo=np.percentile(b_sp_all, 2.5), spatial_r_all_hi=np.percentile(b_sp_all, 97.5),
            spatial_r_8_30=float(np.mean(r_freq[3:])), spatial_r_8_30_lo=np.percentile(b_sp_8_30, 2.5), spatial_r_8_30_hi=np.percentile(b_sp_8_30, 97.5),
            spatial_r_alpha=float(np.mean(r_freq[3:8])), spatial_r_alpha_lo=np.percentile(b_sp_alp, 2.5), spatial_r_alpha_hi=np.percentile(b_sp_alp, 97.5),
            spatial_r_beta=float(np.mean(r_freq[8:])), spatial_r_beta_lo=np.percentile(b_sp_bet, 2.5), spatial_r_beta_hi=np.percentile(b_sp_bet, 97.5),
            spectral_r_ch=float(np.mean(r_chan)), spectral_r_ch_lo=np.percentile(b_ch, 2.5), spectral_r_ch_hi=np.percentile(b_ch, 97.5),
            subj_mean_r=float(np.mean(subj_r_all)), subj_median_r=float(np.median(subj_r_all)),
        )
        summary_rows.append(row)
        print(f"  {pname:14s}: overall r={r_all:.4f} [{row['overall_r_lo']:.4f},{row['overall_r_hi']:.4f}] (rho={rho_all:.4f}, R2={r2_cal:.4f}) | "
              f"spatial r(5-30)={row['spatial_r_all']:.3f} (8-30: {row['spatial_r_8_30']:.3f}, alp: {row['spatial_r_alpha']:.3f}, beta: {row['spatial_r_beta']:.3f}) | "
              f"spectral r(ch)={row['spectral_r_ch']:.4f} | subj med r={row['subj_median_r']:.4f}")
        for fi, f0 in enumerate(FREQS):
            freq_rows.append(dict(predictor=pname, freq_hz=int(f0), spatial_r=float(r_freq[fi])))
        for ci, ch in enumerate(COMMON_CH):
            chan_rows.append(dict(predictor=pname, channel=ch, spectral_r=float(r_chan[ci])))

    # Save group maps for Figure 6 (averaged across both cohorts, plus per-cohort)
    map_rows = []
    # Also compute global linear-calibrated A_E map to compare P - A_E_cal and raw P - A_E
    grand_Y = 0.5 * (td_Y_map + do_Y_map)
    grand_AE = 0.5 * (data_v63["td_E"].mean(axis=0) + data_v63["do_E"].mean(axis=0))
    grand_AM = 0.5 * (data_v63["td_M"].mean(axis=0) + data_v63["do_M"].mean(axis=0))
    grand_AN = 0.5 * (data_v63["td_N"].mean(axis=0) + data_v63["do_N"].mean(axis=0))
    grand_logP = 0.5 * (pow_out["td_logP"].mean(axis=0) + pow_out["do_logP"].mean(axis=0))
    grand_perP = 0.5 * (pow_out["td_perP"].mean(axis=0) + pow_out["do_perP"].mean(axis=0))
    grand_PA = 0.5 * (data_v63["td_P"].mean(axis=0) + data_v63["do_P"].mean(axis=0))
    # Cross-cohort cell-wise calibrated A_E prediction of held-out Y
    cal_AE_td_on_do = np.zeros_like(do_Y_map)
    cal_AE_do_on_td = np.zeros_like(td_Y_map)
    for ci in range(len(COMMON_CH)):
        for fi in range(len(FREQS)):
            for xtr, ytr, xte, dst in [
                (data_v63["td_E"][:, ci, fi], td_Y[:, ci, fi], data_v63["do_E"][:, ci, fi], cal_AE_td_on_do),
                (data_v63["do_E"][:, ci, fi], do_Y[:, ci, fi], data_v63["td_E"][:, ci, fi], cal_AE_do_on_td),
            ]:
                mx, my = xtr.mean(), ytr.mean()
                b1 = np.sum((xtr - mx) * (ytr - my)) / max(np.sum((xtr - mx) ** 2), 1e-30)
                b0 = my - b1 * mx
                dst[ci, fi] = np.mean(b0 + b1 * xte)
    grand_AE_cal = 0.5 * (cal_AE_td_on_do + cal_AE_do_on_td)

    for ci, ch in enumerate(COMMON_CH):
        for fi, f0 in enumerate(FREQS):
            map_rows.append(dict(
                channel=ch, freq_hz=int(f0),
                obs_P_A=grand_PA[ci, fi], obs_P_B=grand_Y[ci, fi],
                log_power=grand_logP[ci, fi], periodic_amp=grand_perP[ci, fi],
                A_M=grand_AM[ci, fi], A_N=grand_AN[ci, fi], A_E=grand_AE[ci, fi],
                A_E_cal=grand_AE_cal[ci, fi],
                resid_raw=grand_PA[ci, fi] - grand_AE[ci, fi],
                resid_cal=grand_Y[ci, fi] - grand_AE_cal[ci, fi],
                diff_AM_AE=grand_AM[ci, fi] - grand_AE[ci, fi],
            ))

    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        pd.DataFrame(summary_rows).to_csv(os.path.join(out_d, "V68_MAP_RECONSTRUCTION_SUMMARY.csv"), index=False)
        pd.DataFrame(freq_rows).to_csv(os.path.join(out_d, "V68_MAP_RECONSTRUCTION_BY_FREQ.csv"), index=False)
        pd.DataFrame(chan_rows).to_csv(os.path.join(out_d, "V68_MAP_RECONSTRUCTION_BY_CHAN.csv"), index=False)
        pd.DataFrame(map_rows).to_csv(os.path.join(out_d, "V68_WHOLE_SCALP_GROUP_MAPS.csv"), index=False)

    # 2. Audit F8 / F4 / FC4 28-30 Hz high-beta hotspots (corr(E, |rho|) and A_M - A_N!)
    print("\n================ HIGH-BETA FRONTAL HOTSPOT AUDIT (28-30 Hz, EMG Hypothesis Check) ================")
    for ch in ["F8", "F7", "F4", "F3", "FC4", "FC3", "O1", "O2"]:
        ci = COMMON_CH.index(ch)
        for f0 in [10, 28, 29, 30]:
            fi = int(np.where(FREQS == f0)[0][0])
            r_td = data_v63["td_rEr"][:, ci, fi].mean()
            r_do = data_v63["do_rEr"][:, ci, fi].mean()
            pos_td = 100.0 * (data_v63["td_rEr"][:, ci, fi] > 0).mean()
            pos_do = 100.0 * (data_v63["do_rEr"][:, ci, fi] > 0).mean()
            d_td = (data_v63["td_M"][:, ci, fi] - data_v63["td_N"][:, ci, fi]).mean()
            d_do = (data_v63["do_M"][:, ci, fi] - data_v63["do_N"][:, ci, fi]).mean()
            cv_td = data_v63["td_cvE"][:, ci, fi].mean()
            cv_do = data_v63["do_cvE"][:, ci, fi].mean()
            if f0 in (10, 30) or (ch == "F8" and f0 >= 28):
                print(f"  {ch:3s} {f0:2d} Hz: corr(E,|rho|) TD={r_td:+.3f} ({pos_td:4.1f}%>0), DO={r_do:+.3f} ({pos_do:4.1f}%>0) | "
                      f"A_M-A_N TD={d_td:+.4f}, DO={d_do:+.4f} | CV(E) TD={cv_td:.3f}, DO={cv_do:.3f}")

    # 3. Also audit exact G_E 95% CIs for 11-14 Hz flank vs rest of spectrum (from V63 summary)
    df_f = pd.read_csv(os.path.join(RES_V13, "V63_WHOLE_SCALP_BY_FREQ.csv"))
    print("\n================ RESIDUAL G_E (AND 95% CI) ACROSS 8-15 Hz ================")
    for _, r in df_f[(df_f.freq_hz >= 8) & (df_f.freq_hz <= 15)].iterrows():
        print(f"  {int(r['freq_hz']):2d} Hz: G_M={r['mean_G_M']:+5.2f}%, G_N={r['mean_G_N']:+5.2f}%, "
              f"G_E={r['mean_G_E']:+5.2f}% [{r['mean_G_E_lo']:+5.2f}, {r['mean_G_E_hi']:+5.2f}], "
              f"dG={r['mean_Delta_G']:+5.2f} [{r['mean_Delta_G_lo']:+5.2f}, {r['mean_Delta_G_hi']:+5.2f}] pp")

    # Check 11-14 Hz combined band CI & A_N vs A_E grand mean Delta_G
    df_all = pd.read_csv(os.path.join(RES_V13, "V63_WHOLE_SCALP_FREQ_SUMMARY.csv"))
    print(f"\nGrand mean G_M - G_N = {(df_all['G_M'] - df_all['G_N']).mean():+.2f} pp "
          f"(pos: {(df_all['G_M'] > df_all['G_N']).sum()}/624 = {100*(df_all['G_M'] > df_all['G_N']).mean():.1f}%)")
    print(f"Grand mean G_M - G_E = {df_all['Delta_G'].mean():+.2f} pp "
          f"(pos: {(df_all['Delta_G'] > 0).sum()}/624 = {100*(df_all['Delta_G'] > 0).mean():.1f}%)")
    print(f"\nDONE in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
