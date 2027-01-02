# -*- coding: utf-8 -*-
"""v78 Final P0/P1 Pre-Freeze Audits for v29 NeuroImage Submission.

Computes five compact, publication-grade audits using canonical cached datasets:
  1. Exact cohort sample-selection flow & demographics (TDBRAIN n=570, Dortmund n=606).
  2. Unified 5,000-draw paired bootstrap (exact v45 seed=42 indices) syncing Table S3g
     (P <-> A_E cross-target transfer) with Main Table 1, plus direct paired A_E vs. A_N comparisons.
  3. Whole-scalp (624 cells) direct paired A_E vs. A_N comparisons & simultaneous participant-level
     bootstrap max-statistic FWER (alpha=0.05) across all 624 channel-frequency cells.
  4. Top-1 cross-segment identification accuracy paired uncertainty (full-gallery paired indicator
     bootstrap + 500 without-replacement subsamples of m=400 per cohort, zero gallery duplicates).
  5. Matched-temporal-support (4-s circular Morlet convolution) 624-cell individual map recovery
     and top-1 identification across all N=1,176 participants, isolating phase marginalization
     from 4-s FFT window support.
"""
import os
import sys
import time
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_v] = "1"
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.fft import fft, ifft

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ_ROOT = V13_ROOT if os.path.isdir(os.path.join(V13_ROOT, "code")) else os.path.dirname(V13_ROOT)
CODE_DIR = os.path.join(PROJ_ROOT, "code")
RES_V13 = os.path.join(V13_ROOT, "04_results")
TD_BASE = os.environ.get("TDBRAIN_PREPROC_DIR", os.path.join(PROJ_ROOT, "data", "tdbrain_preprocessed"))
DO_BASE = os.environ.get("DORTMUND_PREPROC_DIR", os.path.join(PROJ_ROOT, "data", "dortmund_preprocessed"))

sys.path.insert(0, CODE_DIR)
from pacf_core_v7 import FS, CYCLES_COMMON, morlet_kernel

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
DURS = [4, 8, 16, 32, 48]


def audit_1_demographics():
    print("\n=== [1] Cohort Provenance & Demographics ===", flush=True)
    df_raw = pd.read_csv(os.path.join(RES_V13, "V36_SHAPLEY_RAW.csv"))
    ep_df = pd.read_csv(os.path.join(RES_V13, "V19_EPOCH_COUNTS.csv"))
    td_subs = sorted(df_raw[df_raw.dataset == "tdbrain"]["subject"].astype(str).unique())
    do_subs = sorted(df_raw[df_raw.dataset == "dortmund"]["subject"].astype(str).unique())

    xl = pd.read_excel(os.environ.get("TDBRAIN_PARTICIPANTS_XLSX", os.path.join(PROJ_ROOT, "data", "TDBRAIN_participants_V3.1.xlsx")))
    xl_u = xl.drop_duplicates("TDBRAIN_ID").set_index("TDBRAIN_ID")
    td_in = xl_u.loc[td_subs]
    td_ep = ep_df[(ep_df.dataset == "tdbrain") & (ep_df.subject.isin(td_subs))]["n_available"].to_numpy()

    dp = pd.read_csv(os.environ.get("DORTMUND_PARTICIPANTS_TSV", os.path.join(PROJ_ROOT, "data", "dortmund_participants.tsv")), sep="\t").set_index("participant_id")
    do_in = dp.loc[do_subs]
    do_ep = ep_df[(ep_df.dataset == "dortmund") & (ep_df.subject.isin(do_subs))]["n_available"].to_numpy()

    td_ind = td_in["indication"].astype(str).str.strip().value_counts().to_dict()
    td_fem = int((td_in["gender"] == 0).sum())
    do_fem = int((do_in["sex"] == "F").sum())

    rows = [
        dict(
            cohort="TDBRAIN",
            repo_unique_n=1300,
            repo_ec_sessions=1391,
            preprocessed_sessions=620,
            earliest_unique_n=575,
            excluded_lt24_ep=5,
            final_n=len(td_subs),
            age_mean=float(td_in["age"].mean()),
            age_sd=float(td_in["age"].std(ddof=1)),
            age_median=float(td_in["age"].median()),
            age_min=float(td_in["age"].min()),
            age_max=float(td_in["age"].max()),
            female_n=td_fem,
            female_pct=100.0 * td_fem / len(td_subs),
            clinical_summary=f"MDD {td_ind.get('MDD',0)} ({100*td_ind.get('MDD',0)/len(td_subs):.1f}%), Healthy {td_ind.get('HEALTHY',0)} ({100*td_ind.get('HEALTHY',0)/len(td_subs):.1f}%), ADHD {td_ind.get('ADHD',0)} ({100*td_ind.get('ADHD',0)/len(td_subs):.1f}%)",
            epochs_median=float(np.median(td_ep)),
            epochs_iqr_lo=float(np.percentile(td_ep, 25)),
            epochs_iqr_hi=float(np.percentile(td_ep, 75)),
            epochs_min=int(td_ep.min()),
            epochs_max=int(td_ep.max()),
        ),
        dict(
            cohort="Dortmund Vital Study",
            repo_unique_n=608,
            repo_ec_sessions=608,
            preprocessed_sessions=608,
            earliest_unique_n=608,
            excluded_lt24_ep=2,
            final_n=len(do_subs),
            age_mean=float(do_in["age"].mean()),
            age_sd=float(do_in["age"].std(ddof=1)),
            age_median=float(do_in["age"].median()),
            age_min=float(do_in["age"].min()),
            age_max=float(do_in["age"].max()),
            female_n=do_fem,
            female_pct=100.0 * do_fem / len(do_subs),
            clinical_summary="Healthy adult lifespan cohort (100%)",
            epochs_median=float(np.median(do_ep)),
            epochs_iqr_lo=float(np.percentile(do_ep, 25)),
            epochs_iqr_hi=float(np.percentile(do_ep, 75)),
            epochs_min=int(do_ep.min()),
            epochs_max=int(do_ep.max()),
        ),
    ]
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES_V13, "V78_COHORT_DEMOGRAPHICS.csv"), index=False)
    print(out.to_string(index=False), flush=True)
    return td_subs, do_subs


def fit_ols2ch(Xtr_list, ytr, Xte_list, yte):
    n_tr, n_te = ytr.shape[0], yte.shape[0]
    k = len(Xtr_list) + 1
    mse_ch = 0.0
    base_ch = 0.0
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
        base_ch += np.mean((yte[:, ch] - np.mean(b)) ** 2)
    return 0.5 * mse_ch, 1.0 - mse_ch / base_ch


def audit_2_unified_s3g_and_an_ae():
    print("\n=== [2] Unified 5,000-draw S3g Sync & Direct A_E vs. A_N ===", flush=True)
    df = pd.read_csv(os.path.join(RES_V13, "V36_SHAPLEY_RAW.csv"))
    # Also load Split B A_E from V30 / V42 or compute if needed -> check columns of V36_SHAPLEY_RAW and V30_DECOMPOSITION_RAW
    cols_v36 = list(df.columns)
    print("V36 columns:", cols_v36, flush=True)
    # Check where Split-B A_E is stored for Table S3g
    s3g_raw_path = os.path.join(RES_V13, "V42_EXP_D_CROSS_TARGET_RAW.csv")
    has_s3g_raw = os.path.exists(s3g_raw_path)
    if not has_s3g_raw:
        # search 04_results for any CSV with A_E_B or Y_E
        for fn in sorted(os.listdir(RES_V13)):
            if fn.endswith(".csv") and ("CROSS" in fn.upper() or "SYMM" in fn.upper() or "V42" in fn.upper() or "V45" in fn.upper()):
                print("  found:", fn, flush=True)

    # Pivot V36 for exact v45 unified bootstrap (seed=42, B=5000)
    cols = ["P_n", "Y_n", "A_M", "A_N", "A_E"]
    td_subs = sorted(df[df.dataset == "tdbrain"]["subject"].astype(str).unique())
    do_subs = sorted(df[df.dataset == "dortmund"]["subject"].astype(str).unique())
    n_td, n_do = len(td_subs), len(do_subs)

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

    # Also compute exact Split-B A_E for S3g sync if we have cached O1/O2 epochs
    # Check results/cache_tdbrain and cache_dortmund
    cache_td = os.path.join(PROJ_ROOT, "results", "cache_tdbrain")
    cache_do = os.path.join(PROJ_ROOT, "results", "cache_dortmund")
    has_s3g = os.path.exists(cache_td) and os.path.exists(cache_do)
    if has_s3g:
        from scipy.fft import rfft
        from pacf_core_v7 import gaussian_C1
        h = morlet_kernel(FS, 10.0, omega0=7.5)
        H = np.fft.fft(h, n=T)
        nf = T // 2 + 1
        H2 = np.abs(H[:nf]) ** 2
        kk = np.rint(CYCLES_COMMON * FS / 10.0).astype(int)
        kk = kk[kk < T]
        ml = (CYCLES_COMMON[:len(kk)] >= 0.5) & (CYCLES_COMMON[:len(kk)] <= 5.0)
        k_ml = kk[ml]

        def compute_YB_AE(ds, subs, cache_dir):
            # Map subject -> file
            fmap = {}
            for fn in os.listdir(cache_dir):
                if fn.endswith(".npz"):
                    for s in subs:
                        if s in fn:
                            fmap[s] = os.path.join(cache_dir, fn)
                            break
            out_y = {dur: np.empty((len(subs), 2), dtype=float) for dur in DURS}
            for i, s in enumerate(subs):
                z = np.load(fmap[s], allow_pickle=True)
                d = z["data"].astype(float)  # (N_ep, 2, 2000)
                B12 = d[-12:]
                X = rfft(B12, axis=-1)
                W = (np.abs(X) ** 2) * H2[None, None, :]
                G = np.zeros((12, 2, T), dtype=complex)
                G[:, :, :nf] = W
                ac = np.fft.ifft(G, axis=-1)
                rho = ac[:, :, k_ml] / ac[:, :, 0:1]
                ab = np.abs(rho)
                F = gaussian_C1(ab)
                v = np.where(ab > 1e-15, (rho / np.maximum(ab, 1e-15)) * F, 0.0)
                for dur in DURS:
                    n = dur // 4
                    # Last n epochs (matching split B = last n epochs)
                    out_y[dur][i] = np.abs(v[-n:].mean(axis=0)).mean(axis=-1)
            return out_y

        td_YE = compute_YB_AE("tdbrain", td_subs, cache_td)
        do_YE = compute_YB_AE("dortmund", do_subs, cache_do)
        for dur in DURS:
            td_d[dur]["Y_E"] = td_YE[dur]
            do_d[dur]["Y_E"] = do_YE[dur]
        cols_all = cols + ["Y_E"]
    else:
        cols_all = cols

    def eval_pair(tr, te):
        def one(t1, t2):
            mP, qP = fit_ols2ch([t1["P_n"]], t1["Y_n"], [t2["P_n"]], t2["Y_n"])
            mM, qM = fit_ols2ch([t1["A_M"]], t1["Y_n"], [t2["A_M"]], t2["Y_n"])
            mN, qN = fit_ols2ch([t1["A_N"]], t1["Y_n"], [t2["A_N"]], t2["Y_n"])
            mE, qE = fit_ols2ch([t1["A_E"]], t1["Y_n"], [t2["A_E"]], t2["Y_n"])
            mMP, _ = fit_ols2ch([t1["A_M"], t1["P_n"]], t1["Y_n"], [t2["A_M"], t2["P_n"]], t2["Y_n"])
            mNP, _ = fit_ols2ch([t1["A_N"], t1["P_n"]], t1["Y_n"], [t2["A_N"], t2["P_n"]], t2["Y_n"])
            mEP, _ = fit_ols2ch([t1["A_E"], t1["P_n"]], t1["Y_n"], [t2["A_E"], t2["P_n"]], t2["Y_n"])
            res = dict(
                Q2_P=qP, Q2_N=qN, Q2_E=qE,
                G_P2N=1.0 - mN / mP, G_P2E=1.0 - mE / mP,
                G_N2E=1.0 - mE / mN,
                G_M=1.0 - mMP / mM, G_N=1.0 - mNP / mN, G_E=1.0 - mEP / mE,
            )
            res["Delta_MN"] = res["G_M"] - res["G_N"]
            res["Delta_ME"] = res["G_M"] - res["G_E"]
            res["Diff_GE_GN"] = res["G_E"] - res["G_N"]
            res["Diff_GP2E_GP2N"] = res["G_P2E"] - res["G_P2N"]
            res["Diff_Q2E_Q2N"] = qE - qN
            if has_s3g:
                mP_YE, qP_YE = fit_ols2ch([t1["P_n"]], t1["Y_E"], [t2["P_n"]], t2["Y_E"])
                mE_YE, qE_YE = fit_ols2ch([t1["A_E"]], t1["Y_E"], [t2["A_E"]], t2["Y_E"])
                mPE_YE, _ = fit_ols2ch([t1["P_n"], t1["A_E"]], t1["Y_E"], [t2["P_n"], t2["A_E"]], t2["Y_E"])
                res["Q2_P_to_YE"] = qP_YE
                res["Q2_E_to_YE"] = qE_YE
                res["G_P2E_on_YE"] = 1.0 - mE_YE / mP_YE
                res["G_S_given_P"] = 1.0 - mPE_YE / mP_YE
                res["G_P_given_S"] = res["G_E"]
                res["Asym_S_minus_P"] = res["G_S_given_P"] - res["G_P_given_S"]
            return res

        r1, r2 = one(tr, te), one(te, tr)
        return {k: 0.5 * (r1[k] + r2[k]) for k in r1}

    pt_dur = {d: eval_pair(td_d[d], do_d[d]) for d in DURS}
    mnames = list(pt_dur[48].keys())
    pt_pool = {k: float(np.mean([pt_dur[d][k] for d in DURS])) for k in mnames}

    B = 5000
    rng = np.random.default_rng(42)  # EXACT v45 seed=42 sequence!
    b_dur = {d: {k: np.empty(B) for k in mnames} for d in DURS}
    b_pool = {k: np.empty(B) for k in mnames}
    for bi in range(B):
        idx_td = rng.integers(0, n_td, size=n_td)
        idx_do = rng.integers(0, n_do, size=n_do)
        rd = {}
        for dur in DURS:
            tr_td = {c: td_d[dur][c][idx_td] for c in cols_all}
            tr_do = {c: do_d[dur][c][idx_do] for c in cols_all}
            rd[dur] = eval_pair(tr_td, tr_do)
            for k in mnames:
                b_dur[dur][k][bi] = rd[dur][k]
        for k in mnames:
            b_pool[k][bi] = np.mean([rd[d][k] for d in DURS])

    rows = []
    for scope, pdict, bdict in [(f"dur_{d}s", pt_dur[d], b_dur[d]) for d in DURS] + [("pooled_all", pt_pool, b_pool)]:
        for k in mnames:
            arr = bdict[k]
            lo, hi = np.percentile(arr, [2.5, 97.5])
            rows.append(dict(scope=scope, metric=k, point=pdict[k], ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES_V13, "V78_UNIFIED_S3G_AND_AN_AE.csv"), index=False)

    for scope in ["dur_48s", "pooled_all", "dur_16s", "dur_4s"]:
        sub = out[(out.scope == scope) & (out.metric.isin([
            "G_P2N", "G_P2E", "G_N2E", "Diff_GP2E_GP2N", "G_N", "G_E", "Diff_GE_GN",
            "Q2_P", "Q2_N", "Q2_E", "Diff_Q2E_Q2N",
            "Q2_P_to_YE", "Q2_E_to_YE", "G_P2E_on_YE", "G_P_given_S", "G_S_given_P", "Asym_S_minus_P"
        ]))]
        print(f"\n--- {scope} ---", flush=True)
        for _, r in sub.iterrows():
            mult = 1.0 if r["metric"].startswith("Q2") or r["metric"] == "Diff_Q2E_Q2N" else 100.0
            print(f"  {r['metric']:18s}: {r['point']*mult:+.4f} [{r['ci_lo']*mult:+.4f}, {r['ci_hi']*mult:+.4f}]", flush=True)


def batch_ols1_mse(x_tr, y_tr, x_te, y_te):
    mx, my = x_tr.mean(axis=0), y_tr.mean(axis=0)
    dx, dy = x_tr - mx, y_tr - my
    b1 = (dx * dy).sum(axis=0) / np.maximum((dx * dx).sum(axis=0), 1e-30)
    b0 = my - b1 * mx
    return ((y_te - (b0 + b1 * x_te)) ** 2).mean(axis=0)


def batch_ols2_mse(x1_tr, x2_tr, y_tr, x1_te, x2_te, y_te):
    m1, m2, my = x1_tr.mean(axis=0), x2_tr.mean(axis=0), y_tr.mean(axis=0)
    d1, d2, dy = x1_tr - m1, x2_tr - m2, y_tr - my
    s11, s22, s12 = (d1 * d1).sum(axis=0), (d2 * d2).sum(axis=0), (d1 * d2).sum(axis=0)
    s1y, s2y = (d1 * dy).sum(axis=0), (d2 * dy).sum(axis=0)
    det = np.maximum(s11 * s22 - s12 * s12, 1e-30)
    b1 = (s22 * s1y - s12 * s2y) / det
    b2 = (s11 * s2y - s12 * s1y) / det
    b0 = my - b1 * m1 - b2 * m2
    return ((y_te - (b0 + b1 * x1_te + b2 * x2_te)) ** 2).mean(axis=0)


def audit_3_whole_scalp_fwer_and_an_ae():
    print("\n=== [3] Whole-Scalp 624-Cell FWER Max-Statistic & Paired A_E vs. A_N ===", flush=True)
    z = np.load(os.path.join(RES_V13, "V63_WHOLE_SCALP_RAW_CACHE.npz"))
    td_P, td_M, td_N, td_E, td_Y = z["td_P"], z["td_M"], z["td_N"], z["td_E"], z["td_Y"]
    do_P, do_M, do_N, do_E, do_Y = z["do_P"], z["do_M"], z["do_N"], z["do_E"], z["do_Y"]
    n_td, n_do = td_P.shape[0], do_P.shape[0]

    def eval_all(tP, tM, tN, tE, tY, dP, dM, dN, dE, dY):
        def one(xP, xM, xN, xE, ytr, pP, pM, pN, pE, yte):
            rP = batch_ols1_mse(xP, ytr, pP, yte)
            rM = batch_ols1_mse(xM, ytr, pM, yte)
            rN = batch_ols1_mse(xN, ytr, pN, yte)
            rE = batch_ols1_mse(xE, ytr, pE, yte)
            rMP = batch_ols2_mse(xM, xP, ytr, pM, pP, yte)
            rNP = batch_ols2_mse(xN, xP, ytr, pN, pP, yte)
            rEP = batch_ols2_mse(xE, xP, ytr, pE, pP, yte)
            gM = 100.0 * (rM - rMP) / rM
            gN = 100.0 * (rN - rNP) / rN
            gE = 100.0 * (rE - rEP) / rE
            gP2E = 100.0 * (rP - rE) / rP
            gP2N = 100.0 * (rP - rN) / rP
            gN2E = 100.0 * (rN - rE) / rN
            return gM, gN, gE, gM - gE, gM - gN, gP2E, gP2N, gN2E

        a = one(tP, tM, tN, tE, tY, dP, dM, dN, dE, dY)
        b = one(dP, dM, dN, dE, dY, tP, tM, tN, tE, tY)
        return tuple(0.5 * (x + y) for x, y in zip(a, b))

    pt = eval_all(td_P, td_M, td_N, td_E, td_Y, do_P, do_M, do_N, do_E, do_Y)
    gM_pt, gN_pt, gE_pt, dGE_pt, dGN_pt, gP2E_pt, gP2N_pt, gN2E_pt = pt

    B = 1000
    rng = np.random.default_rng(42)
    b_dGE = np.empty((B, 24, 26), dtype=np.float32)
    b_gP2E = np.empty((B, 24, 26), dtype=np.float32)
    b_gN2E = np.empty((B, 24, 26), dtype=np.float32)
    b_diff_GE_GN = np.empty((B, 24, 26), dtype=np.float32)
    for bi in range(B):
        it = rng.integers(0, n_td, size=n_td)
        id_ = rng.integers(0, n_do, size=n_do)
        _, gN, gE, dGE, _, gP2E, _, gN2E = eval_all(
            td_P[it], td_M[it], td_N[it], td_E[it], td_Y[it],
            do_P[id_], do_M[id_], do_N[id_], do_E[id_], do_Y[id_]
        )
        b_dGE[bi] = dGE
        b_gP2E[bi] = gP2E
        b_gN2E[bi] = gN2E
        b_diff_GE_GN[bi] = gE - gN

    # Simultaneous participant-level bootstrap max-t FWER (alpha=0.05, one-sided > 0)
    # Using studentized max-statistic: max_{c,f} (theta* - theta_hat) / SE_{c,f}
    def fwer_surviving(pt_mat, boot_mat):
        se = np.maximum(boot_mat.std(axis=0, ddof=1), 1e-12)
        centered_t = (boot_mat - pt_mat[None, :, :]) / se[None, :, :]
        # Lower simultaneous 95% bound: pt - q95(max_cf centered_t) * se > 0
        # Equivalently: pt / se > q95(max_{c,f} (boot - pt)/se)
        max_t = np.max(centered_t.reshape(B, -1), axis=1)
        crit_t = float(np.percentile(max_t, 95.0))
        obs_t = pt_mat / se
        n_fwer = int((obs_t > crit_t).sum())
        n_uncorr = int((np.percentile(boot_mat, 2.5, axis=0) > 0).sum())
        return n_fwer, n_uncorr, crit_t

    fwer_dG, uncorr_dG, crit_dG = fwer_surviving(dGE_pt, b_dGE)
    fwer_P2E, uncorr_P2E, crit_P2E = fwer_surviving(gP2E_pt, b_gP2E)

    # Band-level & grand-mean paired A_E vs. A_N
    bands = [("Theta (5-7 Hz)", slice(0, 3)), ("Alpha (8-12 Hz)", slice(3, 8)),
             ("Low beta (13-20 Hz)", slice(8, 16)), ("High beta (21-30 Hz)", slice(16, 26)),
             ("All (5-30 Hz)", slice(0, 26))]
    rows = []
    for bname, sl in bands:
        pt_n2e = float(gN2E_pt[:, sl].mean())
        b_n2e = b_gN2E[:, :, sl].mean(axis=(1, 2))
        lo_n2e, hi_n2e = np.percentile(b_n2e, [2.5, 97.5])
        pt_diff = float((gE_pt - gN_pt)[:, sl].mean())
        b_diff = b_diff_GE_GN[:, :, sl].mean(axis=(1, 2))
        lo_d, hi_d = np.percentile(b_diff, [2.5, 97.5])
        rows.append(dict(
            band=bname,
            G_N2E_pct=pt_n2e, G_N2E_lo=lo_n2e, G_N2E_hi=hi_n2e,
            Diff_GE_minus_GN_pp=pt_diff, Diff_lo=lo_d, Diff_hi=hi_d,
            FWER_dG_cells=fwer_dG if bname.startswith("All") else np.nan,
            Uncorr_dG_cells=uncorr_dG if bname.startswith("All") else np.nan,
            FWER_dG_crit_t=crit_dG if bname.startswith("All") else np.nan,
            FWER_P2E_cells=fwer_P2E if bname.startswith("All") else np.nan,
            Uncorr_P2E_cells=uncorr_P2E if bname.startswith("All") else np.nan,
            FWER_P2E_crit_t=crit_P2E if bname.startswith("All") else np.nan,
        ))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES_V13, "V78_WHOLE_SCALP_FWER_AND_AN_AE.csv"), index=False)
    print(f"FWER (alpha=0.05, max-t): Delta_G > 0 in {fwer_dG}/624 ({100*fwer_dG/624:.1f}%, crit_t={crit_dG:.2f}; uncorr 95% CI>0: {uncorr_dG}/624)", flush=True)
    print(f"FWER (alpha=0.05, max-t): G_P->E > 0 in {fwer_P2E}/624 ({100*fwer_P2E/624:.1f}%, crit_t={crit_P2E:.2f}; uncorr 95% CI>0: {uncorr_P2E}/624)", flush=True)
    print(out[["band", "G_N2E_pct", "G_N2E_lo", "G_N2E_hi", "Diff_GE_minus_GN_pp", "Diff_lo", "Diff_hi"]].to_string(index=False), flush=True)


def _compute_circ_kernels():
    kernels = []
    for f0 in FREQS:
        h = morlet_kernel(FS, float(f0), omega0=OMEGA)
        H_circ = fft(h.astype(np.complex64), n=T).astype(np.complex64)
        k = np.rint(CYCLES_COMMON * FS / float(f0)).astype(int)
        k = k[k < T]
        ml = (CYCLES_COMMON[:len(k)] >= 0.5) & (CYCLES_COMMON[:len(k)] <= 5.0)
        k_ml = k[ml]
        kernels.append((H_circ, k_ml))
    return kernels


_CIRC_KERNELS = None


def _proc_circ_subject(args):
    epath, ch_names = args
    z = np.load(epath, allow_pickle=False)
    data = z["data"]
    ch = [str(c) for c in z["channels"]]
    idx = [ch.index(c) for c in ch_names]
    A = data[:N_EP, idx, :].astype(np.float32)
    B = data[-N_EP:, idx, :].astype(np.float32)
    AB = np.concatenate([A, B], axis=0)  # (24, 24, 2000)
    Xf = fft(AB, n=T, axis=-1, workers=1).astype(np.complex64)
    PA_c = np.empty((len(ch_names), len(FREQS)), dtype=np.float64)
    PB_c = np.empty((len(ch_names), len(FREQS)), dtype=np.float64)
    for fi, (H_circ, k_ml) in enumerate(_CIRC_KERNELS):
        Z = ifft(Xf * H_circ[None, None, :], axis=-1, workers=1)
        mag = np.abs(Z)
        U = np.where(mag > 1e-12, Z / np.maximum(mag, 1e-12), 0.0).astype(np.complex64)
        Uf = fft(U, n=T, axis=-1, workers=1)
        # Circular autocorrelation: ifft(|Uf|^2) / T
        ac = ifft(Uf * np.conj(Uf), axis=-1, workers=1)[:, :, k_ml] / float(T)
        PA_c[:, fi] = np.abs(ac[:N_EP].mean(axis=0)).mean(axis=-1)
        PB_c[:, fi] = np.abs(ac[N_EP:].mean(axis=0)).mean(axis=-1)
    return PA_c, PB_c


def corr_matrix(X, Y):
    X0 = X - X.mean(axis=1, keepdims=True)
    Y0 = Y - Y.mean(axis=1, keepdims=True)
    Xn = X0 / np.maximum(np.linalg.norm(X0, axis=1, keepdims=True), 1e-12)
    Yn = Y0 / np.maximum(np.linalg.norm(Y0, axis=1, keepdims=True), 1e-12)
    return Xn @ Yn.T


def top1_indicators(X, Y):
    C = corr_matrix(X, Y)
    N = C.shape[0]
    ar = np.arange(N)
    fwd = (np.argmax(C, axis=1) == ar).astype(float)
    rev = (np.argmax(C, axis=0) == ar).astype(float)
    diag = np.diag(C)
    return diag, 0.5 * (fwd + rev), C


def audit_4_and_5_id_uncertainty_and_matched_circ(td_subs, do_subs):
    global _CIRC_KERNELS
    print("\n=== [4 & 5] Matched-Circular 624-Cell Fingerprinting & Paired Top-1 Uncertainty ===", flush=True)
    t0 = time.time()
    z = np.load(os.path.join(RES_V13, "V63_WHOLE_SCALP_RAW_CACHE.npz"))
    td_P, td_M, td_N, td_E, td_Y = z["td_P"], z["td_M"], z["td_N"], z["td_E"], z["td_Y"]
    do_P, do_M, do_N, do_E, do_Y = z["do_P"], z["do_M"], z["do_N"], z["do_E"], z["do_Y"]
    n_td, n_do = len(td_subs), len(do_subs)

    # Check if matched-circular cache exists
    circ_cache = os.path.join(RES_V13, "V78_WHOLE_SCALP_CIRC_CACHE.npz")
    if os.path.exists(circ_cache):
        zc = np.load(circ_cache)
        td_Pc, td_Yc, do_Pc, do_Yc = zc["td_Pc"], zc["td_Yc"], zc["do_Pc"], zc["do_Yc"]
        print("Loaded cached V78_WHOLE_SCALP_CIRC_CACHE.npz", flush=True)
    else:
        _CIRC_KERNELS = _compute_circ_kernels()
        td_dirs = {}
        for d in sorted(os.listdir(TD_BASE)):
            s = d.split("_ses-")[0]
            if s not in td_dirs:
                td_dirs[s] = os.path.join(TD_BASE, d, "epo_data.npz")
        td_tasks = [(td_dirs[s], COMMON_CH) for s in td_subs]
        do_tasks = [(os.path.join(DO_BASE, s, "epo_data.npz"), COMMON_CH) for s in do_subs]
        print(f"Computing 4-s circular 624-cell P_A, P_B for {n_td}+{n_do} subjects...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            td_res = list(ex.map(_proc_circ_subject, td_tasks))
            do_res = list(ex.map(_proc_circ_subject, do_tasks))
        td_Pc = np.stack([r[0] for r in td_res], axis=0)
        td_Yc = np.stack([r[1] for r in td_res], axis=0)
        do_Pc = np.stack([r[0] for r in do_res], axis=0)
        do_Yc = np.stack([r[1] for r in do_res], axis=0)
        np.savez_compressed(circ_cache, td_Pc=td_Pc, td_Yc=td_Yc, do_Pc=do_Pc, do_Yc=do_Yc)
        print(f"Computed & cached circular 624-cell maps in {time.time() - t0:.1f}s", flush=True)

    # Evaluate training-demeaned identification on BOTH targets:
    # Target 1: Valid P_B (original primary target)
    # Target 2: Matched-circular P_{B,circ} (strictly equal 4-s circular support!)
    def eval_target(target_name, tY, dY):
        preds = {
            "A_E": (td_E, do_E),
            "A_N": (td_N, do_N),
            "A_M": (td_M, do_M),
            "P_valid": (td_P, do_P),
            "P_circ": (td_Pc, do_Pc),
        }
        mu_Y_td, mu_Y_do = tY.mean(axis=0), dY.mean(axis=0)
        Y_do_tr = (dY - mu_Y_td[None, :, :]).reshape(n_do, -1)
        Y_td_tr = (tY - mu_Y_do[None, :, :]).reshape(n_td, -1)

        res_full = {}
        X_tr_store = {}
        for pname, (tX, dX) in preds.items():
            mu_X_td, mu_X_do = tX.mean(axis=0), dX.mean(axis=0)
            X_do_tr = (dX - mu_X_td[None, :, :]).reshape(n_do, -1)
            X_td_tr = (tX - mu_X_do[None, :, :]).reshape(n_td, -1)
            X_tr_store[pname] = (X_td_tr, X_do_tr)
            d_td, ind_td, C_td = top1_indicators(X_td_tr, Y_td_tr)
            d_do, ind_do, C_do = top1_indicators(X_do_tr, Y_do_tr)
            res_full[pname] = dict(
                r_all=np.concatenate([d_td, d_do]),
                r_td=d_td, r_do=d_do,
                ind_td=ind_td, ind_do=ind_do,
                top1=50.0 * (ind_td.mean() + ind_do.mean()),
                C_td=C_td, C_do=C_do,
            )

        # Paired contrasts: (1) full-gallery paired indicator bootstrap (B=1000)
        # (2) 500 without-replacement subsamples of m=400 per cohort (zero duplicates!)
        pairs = [
            ("A_E", "P_valid"), ("A_N", "P_valid"),
            ("A_E", "P_circ"), ("A_N", "P_circ"),
            ("A_E", "A_M"), ("A_N", "A_M"), ("A_E", "A_N"),
        ]
        rng = np.random.default_rng(42)
        B_boot = 1000
        boot_it = [rng.integers(0, n_td, size=n_td) for _ in range(B_boot)]
        boot_id = [rng.integers(0, n_do, size=n_do) for _ in range(B_boot)]

        B_sub = 500
        m_sub = 400
        sub_it = [rng.choice(n_td, size=m_sub, replace=False) for _ in range(B_sub)]
        sub_id = [rng.choice(n_do, size=m_sub, replace=False) for _ in range(B_sub)]

        # Precompute subsampled top-1 accuracy for each predictor using precomputed C matrices!
        sub_top1 = {p: np.empty(B_sub) for p in preds}
        for pname in preds:
            C_td, C_do = res_full[pname]["C_td"], res_full[pname]["C_do"]
            ar = np.arange(m_sub)
            for si in range(B_sub):
                it, id_ = sub_it[si], sub_id[si]
                Ct = C_td[np.ix_(it, it)]
                Cd = C_do[np.ix_(id_, id_)]
                t1_t = 0.5 * ((np.argmax(Ct, axis=1) == ar).mean() + (np.argmax(Ct, axis=0) == ar).mean())
                t1_d = 0.5 * ((np.argmax(Cd, axis=1) == ar).mean() + (np.argmax(Cd, axis=0) == ar).mean())
                sub_top1[pname][si] = 50.0 * (t1_t + t1_d)

        rows = []
        print(f"\n--- Target: {target_name} ---", flush=True)
        for pname in preds:
            rf = res_full[pname]
            print(f"  {pname:8s}: med_r={np.median(rf['r_all']):.4f}, full_top1={rf['top1']:.2f}%, sub400_top1={sub_top1[pname].mean():.2f}% [{np.percentile(sub_top1[pname],2.5):.2f}, {np.percentile(sub_top1[pname],97.5):.2f}]", flush=True)

        for a, b in pairs:
            ra, rb = res_full[a], res_full[b]
            d_med_pt = float(np.median(ra["r_all"]) - np.median(rb["r_all"]))
            pct_gt = 100.0 * float((ra["r_all"] > rb["r_all"]).mean())
            d_t1_pt = float(ra["top1"] - rb["top1"])
            # Full-gallery paired indicator bootstrap
            bt_med = np.empty(B_boot)
            bt_t1 = np.empty(B_boot)
            for bi in range(B_boot):
                it, id_ = boot_it[bi], boot_id[bi]
                bt_med[bi] = np.median(np.concatenate([ra["r_td"][it], ra["r_do"][id_]])) - np.median(np.concatenate([rb["r_td"][it], rb["r_do"][id_]]))
                bt_t1[bi] = 50.0 * ((ra["ind_td"][it].mean() - rb["ind_td"][it].mean()) + (ra["ind_do"][id_].mean() - rb["ind_do"][id_].mean()))
            # Without-replacement m=400 gallery subsampling difference
            sub_diff = sub_top1[a] - sub_top1[b]
            rows.append(dict(
                target=target_name, a=a, b=b,
                a_med_r=float(np.median(ra["r_all"])), b_med_r=float(np.median(rb["r_all"])),
                delta_med_r=d_med_pt, delta_med_lo=float(np.percentile(bt_med, 2.5)), delta_med_hi=float(np.percentile(bt_med, 97.5)),
                pct_a_gt_b=pct_gt,
                a_top1_pct=float(ra["top1"]), b_top1_pct=float(rb["top1"]),
                delta_top1_pp=d_t1_pt,
                paired_ind_lo=float(np.percentile(bt_t1, 2.5)), paired_ind_hi=float(np.percentile(bt_t1, 97.5)),
                sub400_a_mean=float(sub_top1[a].mean()), sub400_b_mean=float(sub_top1[b].mean()),
                sub400_diff_mean=float(sub_diff.mean()),
                sub400_diff_lo=float(np.percentile(sub_diff, 2.5)), sub400_diff_hi=float(np.percentile(sub_diff, 97.5)),
            ))
            print(f"  {a:7s} - {b:7s}: d_med={d_med_pt:+.4f} [{np.percentile(bt_med,2.5):+.4f}, {np.percentile(bt_med,97.5):+.4f}] ({pct_gt:.1f}%) | "
                  f"d_top1={d_t1_pt:+.2f} pp (paired [{np.percentile(bt_t1,2.5):+.2f}, {np.percentile(bt_t1,97.5):+.2f}]; sub400 {sub_diff.mean():+.2f} [{np.percentile(sub_diff,2.5):+.2f}, {np.percentile(sub_diff,97.5):+.2f}])", flush=True)
        return rows

    all_rows = eval_target("Valid_PB", td_Y, do_Y) + eval_target("MatchedCirc_PB", td_Yc, do_Yc)
    out = pd.DataFrame(all_rows)
    out.to_csv(os.path.join(RES_V13, "V78_ID_UNCERTAINTY_AND_MATCHED_CIRC.csv"), index=False)
    print(f"\nSaved V78_ID_UNCERTAINTY_AND_MATCHED_CIRC.csv ({len(out)} rows)", flush=True)


def main():
    t0 = time.time()
    td_subs, do_subs = audit_1_demographics()
    audit_2_unified_s3g_and_an_ae()
    audit_3_whole_scalp_fwer_and_an_ae()
    audit_4_and_5_id_uncertainty_and_matched_circ(td_subs, do_subs)
    print(f"\nALL v78 AUDITS COMPLETE in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
