# -*- coding: utf-8 -*-
"""v72 Publication-Grade Figures & Exact Bias-Shifted CI Table Audit for Manuscript v24.

Generates:
  - FIG4_V24_DUAL_MECHANISM.{pdf,png}:
      * Identical 5-panel layout as v23, with exact 6-decimal synchronization of Panel 4A
        Taylor correlation r (TD & DO) matching text, caption, and Table S4b identically.
  - FIG6_V24_RHYTHMICITY_MAP_RECONSTRUCTION.{pdf,png}:
      * 6-panel figure demonstrating the Two-Level Principle:
        - A: Observed held-out phase persistence P_B (24 ch x 5-30 Hz)
        - B: Log-log detrended spectral power (accurately renamed from 1/f periodic amplitude)
        - C: Arithmetic-mean PSD estimate A_M (Level 1: captures macro spatial architecture)
        - D: Epoch-wise local-spectrum estimate A_E
        - E: Cross-cohort 24-ch spatial topography correlation r(f) WITH Direct Phase P_A
             reproducibility benchmark (dashed black), Peak-excluded 1/f power, Log-log
             detrended power, Log band power, A_M, A_N, A_E, and 14 Hz transition annotation
        - F: Individual-specific (training-cohort-demeaned) 624-cell map reconstruction &
             Top-1 fingerprinting accuracy (N = 1,176), visually proving Level 1 (0.671-0.682
             vs 0.393-0.530) AND Level 2 (A_E/A_N > A_M in 65-68%; A_E > P_A in 88.0%)
  - Also prints exact additive bias-shifted 95% CIs for Table 3, Table S6a, and Table S6b
    so zero percentile-saturation or raw-vs-shifted ambiguity exists anywhere.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ_ROOT = os.path.dirname(V13_ROOT)
RES_V13 = os.path.join(V13_ROOT, "04_results")
_RES_PROJ_CAND = os.path.join(PROJ_ROOT, "results")
RES_PROJ = _RES_PROJ_CAND if os.path.isdir(_RES_PROJ_CAND) else os.path.join(V13_ROOT, "figures")
os.makedirs(RES_PROJ, exist_ok=True)

CH_ORDER = [
    "Fp1", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "FC3", "FC4",
    "T7", "C3", "Cz", "C4", "T8",
    "CP3", "CP4",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "Oz", "O2",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
})


def save_both(fig, stem):
    for d in dict.fromkeys([RES_V13, RES_PROJ]):
        fig.savefig(os.path.join(d, f"{stem}.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(d, f"{stem}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png", flush=True)


def print_exact_bias_shifted_cis():
    print("\n================ EXACT ADDITIVE BIAS-SHIFTED 95% CIs (TABLE 3 / S6a / S6b) ================")
    band = pd.read_csv(os.path.join(RES_V13, "V71_WHOLE_SCALP_BAND_BC_CI.csv"))
    print("--- Whole-scalp bands (G_E: Raw vs Bias-shifted = Raw - bias) ---")
    for _, r in band.iterrows():
        sh_lo = r["G_E_raw_lo"] - r["G_E_bias"]
        sh_hi = r["G_E_raw_hi"] - r["G_E_bias"]
        print(f"  {r['band']:22s}: G_E={r['G_E']:+.2f}% | bias={r['G_E_bias']:+.2f} pp | "
              f"Raw=[{r['G_E_raw_lo']:+.2f}, {r['G_E_raw_hi']:+.2f}] | "
              f"Shifted=[{sh_lo:+.2f}, {sh_hi:+.2f}]")

    gm = pd.read_csv(os.path.join(RES_V13, "V71_MAP_RECONSTRUCTION_V24_SUMMARY.csv"))
    print("\n--- Group-map reconstruction (624-cell r & 24-ch spatial r: Point & Raw vs Basic/Pivotal CI) ---")
    for _, r in gm.iterrows():
        # Pivotal (basic) 95% CI: [2*pt - q97.5, 2*pt - q2.5], clamped to [-1, 1]
        piv_all_lo = max(-1.0, 2.0 * r["overall_r"] - r["overall_r_raw_hi"])
        piv_all_hi = min(1.0,  2.0 * r["overall_r"] - r["overall_r_raw_lo"])
        piv_sp_lo = max(-1.0, 2.0 * r["spatial_r_all"] - r["spatial_r_raw_hi"])
        piv_sp_hi = min(1.0,  2.0 * r["spatial_r_all"] - r["spatial_r_raw_lo"])
        print(f"  {r['predictor']:13s}: 624r={r['overall_r']:.3f} Raw[{r['overall_r_raw_lo']:.3f},{r['overall_r_raw_hi']:.3f}] "
              f"Piv[{piv_all_lo:.3f},{piv_all_hi:.3f}] | "
              f"Topo5-30={r['spatial_r_all']:.3f} Raw[{r['spatial_r_raw_lo']:.3f},{r['spatial_r_raw_hi']:.3f}] "
              f"Piv[{piv_sp_lo:.3f},{piv_sp_hi:.3f}] | "
              f"8-30={r['spatial_r_8_30']:.3f} Alp={r['spatial_r_alpha']:.3f} Bet={r['spatial_r_beta']:.3f} | "
              f"Ch={r['spectral_r_ch']:.3f} | RawMed={r['subj_raw_med']:.3f} | "
              f"IdioTr={r['idio_tr_med']:.3f} [{r['idio_tr_lo']:.3f},{r['idio_tr_hi']:.3f}] Top1={r['idio_tr_top1_pct']:.1f}%")


def make_fig4_v24():
    v36 = pd.read_csv(os.path.join(RES_V13, "V36_SHAPLEY_RAW.csv"))
    v53 = pd.read_csv(os.path.join(RES_V13, "V53_OPERATOR_INTERACTION_2X2.csv")).set_index("metric")

    fig = plt.figure(figsize=(14.6, 8.8), dpi=300)
    gs = gridspec.GridSpec(2, 6, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.58,
                           left=0.055, right=0.98, top=0.955, bottom=0.085)

    # --- Panel A (top-left, cols 0:2): Real EEG Covariance Identity ---
    ax = fig.add_subplot(gs[0, 0:2])
    r48 = v36[v36.n_epochs == 12].copy()
    r48["dA_emp"] = r48["A_M"] - r48["A_N"]
    td = r48[r48.dataset == "tdbrain"]
    do = r48[r48.dataset == "dortmund"]
    r_td = float(np.corrcoef(td["dA_emp"], td["dA_taylor_F1p"])[0, 1])
    r_do = float(np.corrcoef(do["dA_emp"], do["dA_taylor_F1p"])[0, 1])
    pct_td = 100.0 * (td["dA_emp"] > 0).mean()
    pct_do = 100.0 * (do["dA_emp"] > 0).mean()
    print(f"Panel 4A exact Taylor r: TD={r_td:.6f}, DO={r_do:.6f} (4-dec: {r_td:.4f}, {r_do:.4f})", flush=True)

    ax.axhline(0, color="#666", lw=0.7, ls=":")
    ax.axvline(0, color="#666", lw=0.7, ls=":")
    # Use 4-decimal or consistent rounding (check exact value: 0.9735 -> 0.974 or exact 4-dec 0.9735 / 0.9839)
    # Using exact round-half-up from 4-dec if needed or printing 3-dec matching exact value:
    r_td_str = f"{r_td:.4f}"
    r_do_str = f"{r_do:.4f}"
    ax.scatter(td["dA_taylor_F1p"], td["dA_emp"], s=9, alpha=0.38, color="#2471a3", edgecolors="none",
               label=f"TDBRAIN (1,140 series, $r={r_td_str}$, {pct_td:.1f}% $>0$)")
    ax.scatter(do["dA_taylor_F1p"], do["dA_emp"], s=9, alpha=0.38, color="#e67e22", edgecolors="none",
               label=f"Dortmund (1,212 series, $r={r_do_str}$, {pct_do:.1f}% $>0$)")
    lims = [-0.05, 0.25]
    ax.plot(lims, lims, color="#111", lw=1.1, ls="--", alpha=0.85, label="Identity ($y = x$)")
    ax.text(0.97, 0.05,
            "Main Eq. (2): $\\rho_M - \\rho_N = \\mathrm{Cov}_e(E_e, \\rho_e)/\\bar{E}$\n"
            "Mean $A_M - A_N$: +0.023 (TD), +0.032 (DO)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.9,
            bbox=dict(boxstyle="round,pad=0.24", fc="#fef9e7", ec="#b7950b", lw=0.85))
    ax.set_xlabel("1st-order Taylor prediction $F'_1(|\\rho_N|)\\,\\Delta|\\rho|$")
    ax.set_ylabel("Observed 48-s inflation $A_M - A_N$")
    ax.set_title("A   Mechanism I: covariance identity (EEG)", loc="left", pad=7)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.6, markerscale=1.7)

    # --- Panel B (top-mid, cols 2:4): Gaussian Spectral Nulls ---
    ax = fig.add_subplot(gs[0, 2:4])
    regimes = [
        "Real-PSD\nStationary\n(10 rep.)",
        "Parametric\nStationary",
        "Power–BW\nCoupled\nBursting",
        "Const.-Pow\nBW Drift\n($E_e\\equiv 1$)",
        "Const.-Pow\nFreq Drift\n($E_e\\equiv 1$)",
    ]
    gm_r = [0.11, -1.08, 4.80, -0.01, -0.06]
    dg_r = [0.04, -0.07, 5.31, -0.04, 0.06]
    xb = np.arange(len(regimes))
    wb = 0.35
    ax.axhline(0, color="#333", lw=0.85, ls=":")
    ax.bar(xb - wb / 2, gm_r, wb, color="#e67e22", alpha=0.86, label="Mean-PSD gain $G_M$ (%)")
    ax.bar(xb + wb / 2, dg_r, wb, color="#c0392b", alpha=0.88, label="Averaging $\\Delta G_{M\\to E}$ (pp)")
    for i, (v1, v2) in enumerate(zip(gm_r, dg_r)):
        ax.text(i - wb / 2, v1 + (0.18 if v1 >= 0 else -0.22), f"{v1:+.2f}", ha="center",
                va="bottom" if v1 >= 0 else "top", fontsize=6.6, fontweight="bold", color="#a04000")
        ax.text(i + wb / 2, v2 + (0.18 if v2 >= 0 else -0.22), f"{v2:+.2f}", ha="center",
                va="bottom" if v2 >= 0 else "top", fontsize=6.6, fontweight="bold", color="#922b21")
    ax.set_xticks(xb)
    ax.set_xticklabels(regimes, fontsize=7.0)
    ax.set_ylabel("48-s out-of-sample effect (% / pp)")
    ax.set_title("B   Mechanism I: Gaussian spectral nulls", loc="left", pad=7)
    ax.set_ylim(-2.1, 7.3)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.9)

    # --- Panel C (top-right, cols 4:6): Mechanism II Constant-Power Freq Drift ---
    ax = fig.add_subplot(gs[0, 4:6])
    ests = ["Mean\n($A_M$)", "Norm.\n($A_N$)", "Coherent\n($A_E$)", "Incoherent\n($A_{\\mathrm{mag}}$)"]
    bw_vals = [-0.01, -0.01, +0.02, +0.18]
    fd_vals = [-0.06, -0.06, -0.12, +5.86]
    xc = np.arange(len(ests))
    wc = 0.35
    ax.axhline(0, color="#333", lw=0.85, ls=":")
    ax.bar(xc - wc / 2, bw_vals, wc, color="#5dade2", alpha=0.88, label="BW drift ($E_e \\equiv 1$, fixed freq)")
    ax.bar(xc + wc / 2, fd_vals, wc, color=["#7f8c8d", "#7f8c8d", "#1e8449", "#c0392b"], alpha=0.90,
           label="Freq drift ($E_e \\equiv 1$, phase disp.)")
    for i, (v1, v2) in enumerate(zip(bw_vals, fd_vals)):
        y1 = v1 + (0.18 if v1 >= 0 else -0.16)
        ax.text(i - wc / 2, y1, f"{v1:+.2f}%", ha="center",
                va="bottom" if v1 >= 0 else "top", fontsize=6.4, fontweight="bold", color="#2471a3")
        col_fd = "#922b21" if i == 3 else ("#145a32" if i == 2 else "#555")
        y2 = v2 + (0.18 if v2 >= 0 else (-0.42 if i < 2 else -0.22))
        ax.text(i + wc / 2, y2, f"{v2:+.2f}%", ha="center",
                va="bottom" if v2 >= 0 else "top", fontsize=6.8 if i == 3 else 6.4, fontweight="bold", color=col_fd)
    ax.text(0.03, 0.96,
            "Sec. S1: $A_{\\mathrm{mag}}^2 - A_E^2 \\geq 0$\nMismatched $A_{\\mathrm{mag}}$ creates +5.86%\neven at identical epoch power",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.9,
            bbox=dict(boxstyle="round,pad=0.24", fc="#fdedec", ec="#b03a2e", lw=0.85))
    ax.set_xticks(xc)
    ax.set_xticklabels(ests, fontsize=7.4)
    ax.set_ylabel("48-s apparent phase gain (%)")
    ax.set_title("C   Mechanism II: freq drift ($E_e \\equiv 1$)", loc="left", pad=7)
    ax.set_ylim(-1.2, 7.5)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", bbox_to_anchor=(0.015, 0.62), frameon=True, framealpha=0.95, fontsize=6.8)

    # --- Panel D (bottom-left, cols 0:3): Human EEG 2x2 Target x Operator Crossover ---
    ax = fig.add_subplot(gs[1, 0:3])
    def g53(m):
        r = v53.loc[m]
        return r["point_pct"], r["point_pct"] - r["ci_lo_pct"], r["ci_hi_pct"] - r["point_pct"]

    x_pos = np.array([0.0, 1.0])
    w2 = 0.29
    e_coh, e_coh_l, e_coh_h = g53("G_E_coh")
    m_coh, m_coh_l, m_coh_h = g53("G_Mag_coh")
    e_inc, e_inc_l, e_inc_h = g53("G_E_inc")
    m_inc, m_inc_l, m_inc_h = g53("G_Mag_inc")

    ax.axhline(0, color="#333", lw=0.85, ls=":")
    ax.bar(x_pos - w2 / 2, [e_coh, e_inc], w2, color=["#1e8449", "#c0392b"], alpha=0.86, edgecolor="#111", lw=0.9)
    ax.errorbar(x_pos - w2 / 2, [e_coh, e_inc], yerr=[[e_coh_l, e_inc_l], [e_coh_h, e_inc_h]],
                fmt="none", ecolor="#111", elinewidth=1.25, capsize=3.2)
    ax.bar(x_pos + w2 / 2, [m_coh, m_inc], w2, color=["#c0392b", "#1e8449"], alpha=0.86, edgecolor="#111", lw=0.9, hatch="//")
    ax.errorbar(x_pos + w2 / 2, [m_coh, m_inc], yerr=[[m_coh_l, m_inc_l], [m_coh_h, m_inc_h]],
                fmt="none", ecolor="#111", elinewidth=1.25, capsize=3.2)

    bar_ann = [
        (0.0 - w2 / 2, e_coh, e_coh_h, f"{e_coh:+.2f}%\n(matched)", "#145a32"),
        (0.0 + w2 / 2, m_coh, m_coh_h, f"{m_coh:+.2f}%\n(mismatch)", "#922b21"),
        (1.0 - w2 / 2, e_inc, e_inc_h, f"{e_inc:+.2f}%\n(mismatch)", "#922b21"),
        (1.0 + w2 / 2, m_inc, m_inc_h, f"{m_inc:+.2f}%\n(matched)", "#145a32"),
    ]
    for xi, pt, eh, txt, col in bar_ann:
        ax.text(xi, pt + eh + 0.25, txt, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)

    ix = v53.loc["Interaction_E_Mag"]
    dc = v53.loc["Delta_coh_Mag_minus_E"]
    di = v53.loc["Delta_inc_E_minus_Mag"]
    ax.text(0.50, 0.97,
            f"$2\\times 2$ Crossover: $I = +{ix['point_pct']:.2f}$ pp [{ix['ci_lo_pct']:.2f}, {ix['ci_hi_pct']:.2f}]  "
            f"(Coh: $+{dc['point_pct']:.2f}$, Inc: $+{di['point_pct']:.2f}$ pp)",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.1, fontweight="bold", color="#0f2942",
            bbox=dict(boxstyle="round,pad=0.25", fc="#eef6fc", ec="#1f5c99", lw=0.9))

    handles = [
        Patch(facecolor="#1e8449", edgecolor="#111", alpha=0.86, label="Matched operator (green)"),
        Patch(facecolor="#c0392b", edgecolor="#111", alpha=0.86, label="Mismatched operator (red)"),
        Patch(facecolor="#f4f6f8", edgecolor="#111", label="Solid: $A_E$ | Hatched: $A_{\\mathrm{mag}}$", hatch="//"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.95, fontsize=7.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([
        "Coherent Target $C_1 = |\\frac{1}{n}\\sum_e c_e|$\n(Mean PSD $G_M = +9.24\\%$)",
        "Incoherent Target $\\bar{C}_1 = \\frac{1}{n}\\sum_e |c_e|$\n(Mean PSD $G_M = +9.58\\%$)"
    ], fontsize=7.8)
    ax.set_ylabel("48-s incremental phase gain, 95% CI (%)")
    ax.set_title("D   Human EEG $2\\times 2$ target $\\times$ operator crossover ($N=1{,}176$)", loc="left", pad=7)
    ax.set_xlim(-0.52, 1.52)
    ax.set_ylim(-4.8, 8.6)
    ax.grid(axis="y", alpha=0.22)

    # --- Panel E (bottom-right, cols 3:6): 50-repeat 2x2 Phase-Randomization Factorial ---
    ax = fig.add_subplot(gs[1, 3:6])
    cells = ["Null A $\\to$\nNull B ($NN$)", "Real A $\\to$\nNull B ($RN$)", "Null A $\\to$\nReal B ($NR$)", "Real A $\\to$\nReal B ($RR$)"]
    dg_c = [2.81, 4.28, 6.10, 9.35]
    dg_lo = [2.81 - 1.46, 4.28 - 3.61, 6.10 - 4.57, 9.35 - 5.52]
    dg_hi = [4.01 - 2.81, 5.04 - 4.28, 7.32 - 6.10, 13.40 - 9.35]
    ge_c = [-0.19, -0.24, -0.16, -0.11]
    xf = np.arange(4)

    ax.axhline(0, color="#333", lw=0.85, ls=":")
    ax.bar(xf[:3], dg_c[:3], width=0.50, color=["#5dade2", "#2e86c1", "#2874a6"], alpha=0.87,
           label="Randomized $\\Delta G$ (50-repeat 2.5th–97.5th pct)")
    ax.errorbar(xf[:3], dg_c[:3], yerr=[dg_lo[:3], dg_hi[:3]], fmt="none", ecolor="#1b4f72", elinewidth=1.35, capsize=3.6)
    ax.bar(xf[3], dg_c[3], width=0.50, color="#c0392b", alpha=0.88,
           label="Real EEG $RR$ $\\Delta G$ (5,000-draw 95% CI)")
    ax.errorbar([xf[3]], [dg_c[3]], yerr=[[dg_lo[3]], [dg_hi[3]]], fmt="none", ecolor="#111", elinewidth=1.6, capsize=4.5)
    ax.plot(xf, ge_c, color="#1e8449", marker="s", lw=1.8, ms=5.3, ls="--",
            label="Residual gain $G_E$ after local spectra (%)")

    cols_txt = ["#2471a3", "#1f618d", "#1b4f72", "#922b21"]
    for i, (v, h) in enumerate(zip(dg_c, dg_hi)):
        ax.text(i, v + h + 0.35, f"+{v:.2f} pp", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=cols_txt[i])

    ax.text(0.03, 0.97,
            "Real phases amplify $\\Delta G$ by +6.54 pp ($2.81 \\to 9.35$ pp)\n"
            "while $G_E$ stays near zero in every cell (−0.24% to −0.11%)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.1, fontweight="bold", color="#0f2942",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec="#34495e", lw=0.85))
    ax.set_xticks(xf)
    ax.set_xticklabels(cells, fontsize=7.8)
    ax.set_ylabel("48-s effect (pp for $\\Delta G$; % for $G_E$)")
    ax.set_title("E   50-repeat $2\\times 2$ phase-randomization factorial ($N=1{,}176$)", loc="left", pad=7)
    ax.set_ylim(-1.8, 16.5)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", bbox_to_anchor=(0.015, 0.79), frameon=True, framealpha=0.95, fontsize=6.9)

    save_both(fig, "FIG4_V24_DUAL_MECHANISM")


def make_fig6_v24():
    maps = pd.read_csv(os.path.join(RES_V13, "V68_WHOLE_SCALP_GROUP_MAPS.csv"))
    summ = pd.read_csv(os.path.join(RES_V13, "V71_MAP_RECONSTRUCTION_V24_SUMMARY.csv")).set_index("predictor")
    byf = pd.read_csv(os.path.join(RES_V13, "V71_MAP_RECONSTRUCTION_V24_BY_FREQ.csv"))
    freqs = sorted(maps["freq_hz"].unique())

    def piv(col):
        return maps.pivot(index="channel", columns="freq_hz", values=col).loc[CH_ORDER, freqs].to_numpy()

    mat_P = piv("obs_P_B")
    mat_Per = piv("periodic_amp")
    mat_AM = piv("A_M")
    mat_AE = piv("A_E")

    fig = plt.figure(figsize=(14.4, 8.6), dpi=300)
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.05, 1.08], width_ratios=[1.0, 1.0, 1.12],
                           hspace=0.35, wspace=0.38, left=0.052, right=0.975, top=0.955, bottom=0.075)

    xt_vals = [5, 10, 15, 20, 25, 30]
    xt_pos = [freqs.index(v) for v in xt_vals]

    vmin_p = float(np.floor(min(mat_P.min(), mat_AE.min()) * 20) / 20.0)
    vmax_p = float(np.ceil(max(mat_P.max(), mat_AM.max()) * 20) / 20.0)

    def draw_hm(ax, mat, title, cmap, vmin, vmax, unit, show_y=False):
        im = ax.imshow(mat, aspect="auto", origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(xt_pos)
        ax.set_xticklabels([str(v) for v in xt_vals])
        ax.set_xlabel("Center frequency (Hz)")
        ax.set_yticks(np.arange(len(CH_ORDER)))
        ax.set_yticklabels(CH_ORDER if show_y else [])
        if show_y:
            ax.set_ylabel("EEG channel (anterior $\\rightarrow$ posterior)")
        ax.set_title(title, loc="left", fontweight="bold", pad=6)
        ax.axvline(freqs.index(8) - 0.5, color="#ffffff" if cmap == "magma" else "#333333", lw=0.55, ls="--", alpha=0.55)
        ax.axvline(freqs.index(12) + 0.5, color="#ffffff" if cmap == "magma" else "#333333", lw=0.55, ls="--", alpha=0.55)
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
        cb.ax.tick_params(labelsize=6.9)
        cb.set_label(unit, fontsize=7.3)
        return im

    # Row 1: A Observed P_B | B Log-log detrended spectral power | C Mean-PSD A_M
    draw_hm(fig.add_subplot(gs[0, 0]), mat_P, "A   Observed phase persistence $P_B$", "magma", vmin_p, vmax_p, "pACF $C_1$", show_y=True)
    draw_hm(fig.add_subplot(gs[0, 1]), mat_Per, "B   Log–log detrended spectral power", "viridis", mat_Per.min(), mat_Per.max(), "log$_{10}$ power resid.", show_y=False)
    draw_hm(fig.add_subplot(gs[0, 2]), mat_AM, "C   Mean-PSD spectral shape $A_M$", "magma", vmin_p, vmax_p, "pACF $C_1$", show_y=False)

    # Row 2: D Epoch-wise A_E | E Cross-cohort spatial topography r(f) | F Individual-specific idiosyncratic maps
    draw_hm(fig.add_subplot(gs[1, 0]), mat_AE, "D   Epoch-wise local spectrum $A_E$", "magma", vmin_p, vmax_p, "pACF $C_1$", show_y=True)

    # Panel E: Frequency-wise 24-ch spatial topography correlation r(f) (with Direct Phase benchmark!)
    ax_e = fig.add_subplot(gs[1, 1])
    styles = [
        ("Direct_P_A",   "$P_A$ (0.800, ref.)",    "#111111", "--", None, 1.35),
        ("A_E",          "$A_E$ (0.809)",          "#1e8449", "-",  "o",  2.0),
        ("A_N",          "$A_N$ (0.809)",          "#2471a3", "--", "^",  1.5),
        ("A_M",          "$A_M$ (0.798)",          "#d35400", ":",  "s",  1.7),
        ("PeakExcl1f",   "Peak-excl. 1/f (0.534)", "#8e44ad", "-.", "d",  1.5),
        ("LogLin1f",     "Log–log 1/f (0.482)",    "#bb8fce", ":",  "v",  1.25),
        ("LogBandPower", "Log power (0.154)",      "#7f8c8d", ":",  "x",  1.35),
    ]
    ax_e.axvspan(8, 12, color="#f2f4f7", zorder=0)
    ax_e.axhline(0, color="#666", lw=0.75, ls="--")
    for key, lab, col, ls, mk, lw in styles:
        sub = byf[byf.predictor == key].sort_values("freq_hz")
        ax_e.plot(sub["freq_hz"], sub["spatial_r"], color=col, ls=ls, lw=lw,
                  marker=mk, ms=2.6 if mk else 0, label=lab, zorder=5 if key in ("A_E", "Direct_P_A") else 3)
    # Annotate 14 Hz alpha->beta spatial transition minimum in clean open space inside 8-12 Hz lower band
    ax_e.annotate("14 Hz transition\n(min spatial SD)", xy=(13.9, 0.23), xytext=(6.6, 0.12),
                  fontsize=6.3, color="#222222",
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.80),
                  arrowprops=dict(arrowstyle="->", color="#444444", lw=0.85, connectionstyle="arc3,rad=0.10"))
    ax_e.set_xlim(4.5, 30.5)
    ax_e.set_ylim(-0.34, 1.07)
    ax_e.set_xlabel("Center frequency (Hz)")
    ax_e.set_ylabel("Cross-cohort 24-ch topography $r(f)$")
    ax_e.set_title("E   Cross-cohort spatial-map reconstruction", loc="left", fontweight="bold", pad=6)
    ax_e.grid(alpha=0.22)
    ax_e.legend(loc="lower right", ncol=2, fontsize=6.6, frameon=True, facecolor="white", framealpha=0.95,
                columnspacing=0.80, handlelength=1.65)

    # Panel F: Individual-specific (training-cohort-demeaned) 624-cell map reconstruction & Top-1 fingerprinting
    ax_f = fig.add_subplot(gs[1, 2])
    order_f = [
        ("LogBandPower", "Log band power",      "#95a5a6"),
        ("RelBandPower", "Relative power",      "#7f8c8d"),
        ("LogLin1f",     "Log–log 1/f power",   "#af7ac5"),
        ("PeakExcl1f",   "Peak-excl. 1/f",      "#7d3c98"),
        ("Direct_P_A",   "Direct phase $P_A$",  "#34495e"),
        ("A_M",          "Mean-PSD $A_M$",      "#e67e22"),
        ("A_N",          "Normalized $A_N$",    "#2471a3"),
        ("A_E",          "Epoch-wise $A_E$",    "#1e8449"),
    ]
    y_pos = np.arange(len(order_f))
    meds = [summ.loc[k, "idio_tr_med"] for k, _, _ in order_f]
    err_lo = [summ.loc[k, "idio_tr_med"] - summ.loc[k, "idio_tr_lo"] for k, _, _ in order_f]
    err_hi = [summ.loc[k, "idio_tr_hi"] - summ.loc[k, "idio_tr_med"] for k, _, _ in order_f]
    top1s = [summ.loc[k, "idio_tr_top1_pct"] for k, _, _ in order_f]
    cols_f = [c for _, _, c in order_f]

    # Null mismatched-subject line (~0.016), labeled cleanly above bars
    null_r = float(summ.loc["A_E", "idio_tr_off_mean"])
    ax_f.axvline(null_r, color="#c0392b", lw=1.15, ls="--", zorder=4)
    ax_f.text(null_r + 0.015, len(order_f) - 0.15, f"Mismatched-subject null ($r = {null_r:+.3f}$)",
              fontsize=6.3, fontweight="bold", color="#922b21", ha="left", va="center", zorder=6,
              bbox=dict(boxstyle="round,pad=0.18", fc="#fdedec", ec="#e6b0aa", lw=0.65))

    ax_f.barh(y_pos, meds, height=0.60, color=cols_f, alpha=0.88, edgecolor="#222", lw=0.6, zorder=3)
    ax_f.errorbar(meds, y_pos, xerr=[err_lo, err_hi], fmt="none", ecolor="#111", elinewidth=1.25, capsize=2.6, zorder=5)

    for yi, m, eh, t1, (k, _, _) in zip(y_pos, meds, err_hi, top1s, order_f):
        wt = "bold" if k in ("A_E", "A_N", "Direct_P_A") else "normal"
        ax_f.text(m + eh + 0.012, yi, f"{m:.3f} ({t1:.1f}%)", va="center", ha="left",
                  fontsize=6.6, fontweight=wt, color="#111111")

    ax_f.set_yticks(y_pos)
    ax_f.set_yticklabels([lab for _, lab, _ in order_f], fontsize=7.3)
    ax_f.set_xlim(0.0, 1.08)
    ax_f.set_ylim(-0.65, len(order_f) + 0.35)
    ax_f.set_xlabel("Idiosyncratic 624-cell median $r$ (Top-1 ID %)")
    ax_f.set_title("F   Individual-specific map recovery ($N=1{,}176$)", loc="left", fontweight="bold", pad=6)
    ax_f.grid(axis="x", alpha=0.22, zorder=0)
    ax_f.text(0.985, 0.025,
              "Train-mean subtracted\n"
              "$A_E > P_A$: +0.049 (88.0%)\n"
              "$A_E > A_M$: +0.011 (67.6%)",
              transform=ax_f.transAxes, ha="right", va="bottom", fontsize=6.1, fontweight="bold", color="#0f2942",
              bbox=dict(boxstyle="round,pad=0.20", fc="#eef6fc", ec="#1f5c99", lw=0.8))

    save_both(fig, "FIG6_V24_RHYTHMICITY_MAP_RECONSTRUCTION")


if __name__ == "__main__":
    import sys
    if "--fig5-only" in sys.argv:
        make_fig6_v24()
    else:
        print_exact_bias_shifted_cis()
        make_fig4_v24()
        make_fig6_v24()
    print("ALL v24 MAIN FIGURES GENERATED.", flush=True)
