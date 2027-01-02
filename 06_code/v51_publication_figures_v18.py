# -*- coding: utf-8 -*-
"""v51 Publication-grade figure suite for Manuscript v18 (NeuroImage):
  - FIG1_V18_NONIDENTIFIABILITY.pdf/.png
      Panels A-C identical to v17; Panel D enlarged typography for journal print readability.
  - FIG2_V18_AVERAGING_AND_REDUNDANCY.pdf/.png   [HERO FIGURE - Results 2.2]
      A: Spectral baseline comparison (A_M, A_W, A_log, A_N, A_E) + Shapley weighting callout
      B: Extended continuous normalization path alpha in [-1, 2] highlighting Corollary alpha=1 uniqueness
      C: Synthetic split-A-only epoch-gain intervention (G_M: 9.24% -> 26.48%; G_N/G_E invariant)
      D: Direct Relative MSE comparison (P, A_M, A_N, A_E, A_M+P, A_M+A_N, A_M+A_E, A_M+A_E+P)
         showing A_M+A_E (89.40) matches A_M+P (89.33) within 0.07 pts (99.2% recovery, 91.6% redundancy)
  - FIG3_V16_EXTERNAL_PREDICTION.pdf/.png        [Retained unchanged - Results 2.3]
  - FIG4_V18_MECHANISM_AND_OPERATOR.pdf/.png     [NEW LASER-FOCUSED MECHANISM FIGURE - Results 2.4]
      A: Real EEG 48-s scatter plot of observed (A_M - A_N) vs. covariance-identity 1st-order Taylor prediction
         across TDBRAIN (r=0.974) and Dortmund (r=0.984)
      B: Gaussian spectral nulls (stationary real-PSD null & parametric regimes; only power-bandwidth
         coupled bursting generates +5.31 pp; exact realized constant-power controls vanish)
      C: 50-repeat 2x2 Phase-Randomization Factorial (NN, RN, NR, RR + 9.35 = 2.81+1.47+3.29+1.79 breakdown)
      D: Coherent (C_1) vs. Incoherent (C_1_bar) operator matching (A_M, A_N, A_E, A_mag),
         showing double dissociation: invariance + aggregation operator must BOTH match
  - FIG_S1_V18_TRANSPLANTATION.pdf/.png          [Supplementary Figure S1]
      Cross-subject spectral transplantation across TDBRAIN & Dortmund O1/O2 (95% two-way cluster CIs)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ_ROOT = os.path.dirname(V13_ROOT)
RES_V13 = os.path.join(V13_ROOT, "04_results")
_RES_PROJ_CAND = os.path.join(PROJ_ROOT, "results")
RES_PROJ = _RES_PROJ_CAND if os.path.isdir(_RES_PROJ_CAND) else os.path.join(V13_ROOT, "figures")
os.makedirs(RES_PROJ, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.1,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.1,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.8,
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


def make_fig1_v18():
    demo = np.load(os.path.join(RES_V13, "V42_EXP_C_DEMO_CURVES.npz"), allow_pickle=True)
    pairs = pd.read_csv(os.path.join(RES_V13, "V42_EXP_C_CONSTRUCTIVE_PAIRS.csv"))

    freqs = demo["freqs"]
    fmask = (freqs >= 5.0) & (freqs <= 16.0)
    f = freqs[fmask]
    SA, SB = demo["SA"][fmask], demo["SB"][fmask]
    qA, qB = demo["qA"][fmask], demo["qB"][fmask]
    cyc = demo["cyc"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))
    plt.subplots_adjust(wspace=0.31, hspace=0.37)

    # Panel A
    ax = axes[0, 0]
    norm_fac = np.max(SA)
    ax.plot(f, SA / norm_fac, color="#2471a3", lw=2.6, label="Recording A ($6\\,x_a + 6\\,x_b$, gains $1, 1$)")
    ax.plot(f, SB / norm_fac, color="#e67e22", lw=1.8, ls="--", label="Recording B ($9\\sqrt{2/3}\\,x_a + 3\\sqrt{2}\\,x_b$)")
    rel_err = np.max(np.abs(demo["SA"] - demo["SB"])) / np.max(demo["SA"])
    ax.text(0.97, 0.72,
            f"$\\bar{{S}}_A(f) \\equiv \\bar{{S}}_B(f)$\nmax rel. diff = {rel_err:.1e}\n\nAny $g(\\bar{{S}})$ gives\nidentical outputs",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.1,
            bbox=dict(boxstyle="round,pad=0.30", fc="#f8f9fa", ec="#7f8c8d", lw=0.9))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean PSD $\\bar{S}(f)$ (peak-normalized)")
    ax.set_title("A. Identical arithmetic mean PSD on real EEG", loc="left", pad=8)
    ax.set_xlim(5, 16)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel B
    ax = axes[0, 1]
    ax.plot(cyc, demo["CA"], color="#2471a3", lw=2.2, label=f"Observed $C_A(\\tau)$ (mean {demo['CA'].mean():.3f})")
    ax.plot(cyc, demo["CB"], color="#e67e22", lw=2.2, label=f"Observed $C_B(\\tau)$ (mean {demo['CB'].mean():.3f})")
    ax.plot(cyc, demo["AEA"], color="#2471a3", lw=1.6, ls="--", alpha=0.85, label=f"Local-spectrum $A_{{E,A}}$ ({demo['AEA'].mean():.3f})")
    ax.plot(cyc, demo["AEB"], color="#e67e22", lw=1.6, ls="--", alpha=0.85, label=f"Local-spectrum $A_{{E,B}}$ ({demo['AEB'].mean():.3f})")
    ax.plot(cyc, demo["AMA"], color="#c0392b", lw=1.6, ls=":", label=f"Mean-PSD $A_{{M,A}} = A_{{M,B}}$ ({demo['AMA'].mean():.3f})")
    ax.set_xlabel("Lag (cycles at 10 Hz)")
    ax.set_ylabel("Phase autocorrelation $C_1(\\tau)$")
    ax.set_title("B. Divergent real pACF despite identical mean PSD", loc="left", pad=8)
    ax.set_xlim(0.5, 5.0)
    ax.set_ylim(0.10, 0.96)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.5)

    # Panel C
    ax = axes[1, 0]
    ax.plot(f, qA, color="#2471a3", lw=2.2, label="Normalized mean $\\bar{q}_A(f) = \\frac{1}{2}q_a + \\frac{1}{2}q_b$")
    ax.plot(f, qB, color="#e67e22", lw=2.2, label="Normalized mean $\\bar{q}_B(f) = \\frac{3}{4}q_a + \\frac{1}{4}q_b$")
    ax.fill_between(f, qA, qB, color="#e67e22", alpha=0.14)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized filtered density $\\bar{q}(f)$")
    ax.set_title("C. Epoch-normalized mean $\\bar{q}(f)$ separates A and B", loc="left", pad=8)
    ax.set_xlim(6.5, 14.8)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)

    ins = ax.inset_axes([0.64, 0.42, 0.34, 0.48])
    vals = [pairs["dC_real"].mean(), pairs["dC_AM"].mean(), pairs["dC_AN"].mean(), pairs["dC_AE"].mean()]
    cols = ["#34495e", "#c0392b", "#2471a3", "#1e8449"]
    labs = ["Real\n$\\Delta C$", "$A_M$\n(0)", "$A_N$", "$A_E$"]
    ins.bar(range(4), vals, color=cols, alpha=0.86, width=0.60)
    ins.axhline(0, color="#333", lw=0.7)
    ins.set_xticks(range(4))
    ins.set_xticklabels(labs, fontsize=7.0)
    ins.set_ylabel("Mean $C_B - C_A$", fontsize=7.1)
    ins.set_title("200 real EEG pairs\n(189/200 $C_B > C_A$)", fontsize=7.2, fontweight="bold")
    ins.set_ylim(-0.01, 0.116)
    for i, v in enumerate(vals):
        ins.text(i, v + 0.004, f"{v:.3f}" if abs(v) > 1e-6 else "0.000", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    # Panel D: Enlarged-font branching information structure + Maximal Invariant Theorem
    ax = axes[1, 1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("D. Branching spectral representations & maximal invariant", loc="left", pad=8)

    def node(x, y, w, h, text, fc, ec, lw=1.35, fs=8.8, bold=False):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.09,rounding_size=0.16",
                                   facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color="#111", fontweight="bold" if bold else "normal", linespacing=1.24)

    def arrow(x1, y1, x2, y2, col="#444"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.50,head_width=0.28", color=col, lw=1.4))

    # Top root
    node(1.4, 8.35, 7.2, 1.40,
         "Epoch-wise spectra $\\{W_e\\}_{e=1}^n$,  $W_e = E_e\\,q_e$\n(epoch power $E_e$, normalized shape $q_e$)",
         "#f4f6f8", "#2c3e50", lw=1.45, fs=8.9)

    # Left branch: Mean PSD
    arrow(3.3, 8.28, 1.90, 7.20, "#b03a2e")
    node(0.05, 5.40, 3.65, 1.68,
         "Mean PSD $\\bar{S} = \\frac{1}{n}\\sum_e W_e$\n(power-weighted;\nloses $q_e$ distribution)",
         "#fdedec", "#b03a2e", lw=1.35, fs=8.5)

    arrow(1.88, 5.32, 1.88, 4.18, "#b03a2e")
    node(0.05, 2.50, 3.65, 1.55,
         "$A_M$ (+9.24% gain)\n$\\rho_M = \\sum_e w_e \\rho_e$",
         "#fdedec", "#b03a2e", lw=1.40, fs=8.8)

    # Right branch: Maximal invariant
    arrow(6.7, 8.28, 7.05, 7.20, "#1f5c99")
    node(4.00, 5.40, 5.75, 1.68,
         "Maximal invariant $\\mu = \\frac{1}{n}\\sum_e \\delta_{q_e}$\nAll rescaling- & permutation-invariant\nspectral stats satisfy $T(\\{W_e\\}) = F(\\mu)$",
         "#eef6fc", "#1f5c99", lw=1.45, fs=8.3)

    # Two sub-branches from mu
    arrow(5.55, 5.32, 5.35, 4.18, "#2471a3")
    node(3.95, 2.50, 2.75, 1.55,
         "1st moment $\\bar{q}$\n$A_N$ (+0.02%)",
         "#eaf2f8", "#2471a3", lw=1.35, fs=8.7)

    arrow(8.35, 5.32, 8.40, 4.18, "#1e8449")
    node(6.95, 2.50, 2.80, 1.55,
         "$\\int \\Phi(\\rho_q)\\,d\\mu$\n$A_E$ ($-$0.11%)",
         "#eafaf1", "#1e8449", lw=1.35, fs=8.7)

    # Bottom banner: exact covariance discrepancy
    node(0.15, 0.25, 9.60, 1.75,
         "Exact discrepancy between branches (non-invertible either way):\n"
         "$\\rho_M(\\tau) - \\rho_N(\\tau) = \\mathrm{Cov}_e\\!\\left(E_e,\\; \\rho_e(\\tau)\\right) \\;/\\; \\bar{E}$",
         "#fef9e7", "#b7950b", lw=1.35, fs=9.0)

    fig.suptitle("Why the Mean Power Spectrum Cannot Identify Multi-Epoch Phase Persistence",
                 fontsize=11.8, fontweight="bold", y=0.992)
    save_both(fig, "FIG1_V18_NONIDENTIFIABILITY")


def make_fig2_v18():
    u45 = pd.read_csv(os.path.join(RES_V13, "V45_UNIFIED_PRIMARY_BOOTSTRAP.csv"))
    expD = pd.read_csv(os.path.join(RES_V13, "V42_EXP_D_EXTENDED_ALPHA.csv"))
    expE = pd.read_csv(os.path.join(RES_V13, "V42_EXP_E_GAIN_INTERVENTION.csv"))

    d48 = u45[u45.scope == "dur_48s"].set_index("metric")

    def g(m, scale=100.0):
        r = d48.loc[m]
        pt = scale * r["point"]
        return pt, pt - scale * r["ci_lo"], scale * r["ci_hi"] - pt

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8))
    plt.subplots_adjust(wspace=0.40, hspace=0.40)

    # Panel A: Spectral representations + Shapley weighting dominance
    ax = axes[0, 0]
    items = [
        ("Linear mean PSD ($A_M$)", *g("G_M"), "#c0392b"),
        ("Power-weighted epoch ($A_W$)", *g("G_W"), "#a93226"),
        ("Log / dB mean PSD ($A_{\\mathrm{log}}$)", *g("G_L"), "#8e44ad"),
        ("Normalized mean PSD ($A_N$)", *g("G_N"), "#2471a3"),
        ("Epoch-wise analytic ($A_E$)", *g("G_E"), "#1e8449"),
    ]
    yp = np.arange(len(items))[::-1]
    ax.axvline(0, color="#333", lw=0.9, ls=":")
    for y, (lab, pt, el, eh, col) in zip(yp, items):
        ax.barh(y, pt, height=0.56, color=col, alpha=0.86)
        ax.errorbar(pt, y, xerr=[[el], [eh]], fmt="none", ecolor="#111", elinewidth=1.25, capsize=3.0)
        ax.text(max(pt + eh, 0.4) + 0.35, y, f"{pt:+.2f}%", va="center", ha="left", fontsize=8.2, fontweight="bold", color=col)
    dw = d48.loc["D_weight"]
    dn = d48.loc["D_nonlinear"]
    dt = d48.loc["Delta_tot"]
    ax.text(0.97, 0.08,
            f"2×2 Shapley decomposition ($\\Delta G = +{100*dt['point']:.2f}$ pp):\n"
            f"  Epoch weighting: $+{100*dw['point']:.2f}$ pp [{100*dw['ci_lo']:.2f}, {100*dw['ci_hi']:.2f}]\n"
            f"  Nonlinearity order: ${100*dn['point']:+.2f}$ pp [{100*dn['ci_lo']:.2f}, {100*dn['ci_hi']:.2f}]",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.30", fc="#f8f9fa", ec="#34495e", lw=0.9))
    ax.set_yticks(yp)
    ax.set_yticklabels([x[0] for x in items], fontsize=8.3)
    ax.set_xlabel("48-s incremental phase MSE reduction, 95% CI (%)")
    ax.set_title("A. Matching epoch weights eliminates apparent phase gain", loc="left", pad=8)
    ax.set_xlim(-3.2, 17.5)
    ax.grid(axis="x", alpha=0.22)

    # Panel B: Extended Continuous Normalization Path alpha in [-1, 2]
    ax = axes[0, 1]
    al = expD["alpha"].to_numpy()
    gp = 100.0 * expD["G_phase"].to_numpy()
    gp_lo = gp - 100.0 * expD["G_phase_lo"].to_numpy()
    gp_hi = 100.0 * expD["G_phase_hi"].to_numpy() - gp
    g2 = 100.0 * expD["G_P_to_A"].to_numpy()
    g2_lo = g2 - 100.0 * expD["G_P_to_A_lo"].to_numpy()
    g2_hi = 100.0 * expD["G_P_to_A_hi"].to_numpy() - g2
    ax.axhline(0, color="#333", lw=0.9, ls=":")
    ax.axvline(1.0, color="#2471a3", lw=1.2, ls="--", alpha=0.80)
    ax.errorbar(al, gp, yerr=[gp_lo, gp_hi], color="#c0392b", marker="o", lw=1.9, ms=5.3, capsize=2.8,
                label="Apparent phase gain $G(\\alpha)$ (%)")
    ax.errorbar(al + 0.03, g2, yerr=[g2_lo, g2_hi], color="#1e8449", marker="s", ls="--", lw=1.8, ms=4.9, capsize=2.8,
                label="Spectral gain over phase $G_{P\\to A_\\alpha}$ (%)")
    ax.annotate("Unique invariant weight (Corollary): $\\alpha = 1.00$\nMin evaluated $G$: +0.02% [CI: 0.75–1.00]\nPeak accuracy: $\\alpha = 0.75$ (+10.6%)",
                xy=(1.0, 0.02), xytext=(-0.22, -29.0),
                arrowprops=dict(arrowstyle="->", color="#2471a3", lw=1.2),
                fontsize=7.4, fontweight="bold", color="#1b4f72",
                bbox=dict(boxstyle="round,pad=0.28", fc="#eef6fc", ec="#2471a3", lw=0.85))
    ax.set_xlabel("Normalization exponent $\\alpha$ in $w_e(\\alpha) \\propto E_e^{1-\\alpha}$")
    ax.set_ylabel("48-s out-of-cohort MSE gain, 95% CI (%)")
    ax.set_title("B. Continuous normalization path $\\alpha \\in [-1, 2]$", loc="left", pad=8)
    ax.set_xlim(-1.18, 2.18)
    ax.set_ylim(-38.0, 32.0)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=7.6)

    # Panel C: Synthetic Epoch-Gain Intervention on Split A only
    ax = axes[1, 0]
    sig = expE["sigma"].to_numpy()
    gm = 100.0 * expE["G_M_mean"].to_numpy()
    gm_sd = 100.0 * expE["G_M_sd"].to_numpy()
    gn = 100.0 * expE["G_N_mean"].to_numpy()
    ge = 100.0 * expE["G_E_mean"].to_numpy()
    ax.axhline(0, color="#333", lw=0.9, ls=":")
    ax.errorbar(sig, gm, yerr=gm_sd, color="#c0392b", marker="o", lw=2.1, ms=6.0, capsize=3.3,
                label="Linear mean PSD ($G_M$, mean $\\pm$ SD)")
    ax.plot(sig, gn, color="#2471a3", marker="^", ls="--", lw=1.8, ms=5.8, label="Normalized mean PSD ($G_N$: invariant)")
    ax.plot(sig, ge, color="#1e8449", marker="s", ls="-.", lw=1.8, ms=5.5, label="Epoch-wise analytic ($G_E$: invariant)")
    for s, v, sd in zip(sig, gm, gm_sd):
        ax.text(s, v + sd + 0.75, f"+{v:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#922b21")
    ax.set_xlabel("Synthetic split-A epoch gain SD $\\sigma$ ($x'_e = e^{\\sigma z_e} x_e$)")
    ax.set_ylabel("48-s apparent phase gain (%)")
    ax.set_title("C. Rescaling epoch amplitudes inflates $G_M$ without altering phase", loc="left", pad=8)
    ax.set_xticks(sig)
    ax.set_ylim(-2.5, 31.5)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.6)

    # Panel D (UPGRADED): Direct Relative MSE comparison showing A_M+A_E matches A_M+P directly
    ax = axes[1, 1]
    rows_d = [
        ("Direct phase ($P$)", "RelMSE_P", "#7f8c8d", "o"),
        ("Mean PSD ($A_M$)", "RelMSE_M", "#c0392b", "v"),
        ("Normalized PSD ($A_N$)", "RelMSE_N", "#2471a3", "^"),
        ("Epoch-wise analytic ($A_E$)", "RelMSE_E", "#1e8449", "s"),
        ("$A_M + P$ (add phase)", "RelMSE_MP", "#d35400", "D"),
        ("$A_M + A_N$ (add norm. PSD)", "RelMSE_MN", "#2980b9", "^"),
        ("$A_M + A_E$ (add local spec.)", "RelMSE_ME", "#145a32", "s"),
        ("$A_M + A_E + P$ (full joint)", "RelMSE_MEP", "#34495e", "P"),
    ]
    yd = np.arange(len(rows_d))[::-1]
    ax.axvline(100.0, color="#7f8c8d", lw=0.9, ls="--", alpha=0.8)
    # Highlight band around A_M + P vs A_M + A_E (rows index 4, 5, 6 -> y = 3, 2, 1)
    ax.axhspan(0.55, 3.45, color="#eafaf1", alpha=0.55, zorder=0)

    for y, (lab, key, col, mk) in zip(yd, rows_d):
        pt, el, eh = g(key, scale=1.0)
        if key == "RelMSE_P":
            ax.plot(pt, y, marker=mk, color=col, ms=6.8, zorder=4)
            ax.text(pt + 0.65, y, f"{pt:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color=col)
        else:
            ax.errorbar(pt, y, xerr=[[el], [eh]], fmt=mk, color=col, ecolor=col,
                        ms=6.4, lw=1.65, capsize=3.0, zorder=4)
            ax.text(pt + eh + 0.45, y, f"{pt:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color=col)

    recE = d48.loc["Recov_R_E"]
    redE = d48.loc["Redund_E"]
    ax.text(0.50, 0.03,
            f"$A_M+A_E$ (89.40) vs. $A_M+P$ (89.33): $\\Delta = 0.07$ pts   |   "
            f"Recovery $\\mathcal{{R}} = {100*recE['point']:.1f}\\%$ [{100*recE['ci_lo']:.1f}, {100*recE['ci_hi']:.1f}%]\n"
            f"Joint predictive redundancy $1-U_P = {100*redE['point']:.1f}\\%$ [95% CI: {100*redE['ci_lo']:.1f}, {100*redE['ci_hi']:.1f}%]",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=7.35, fontweight="bold", color="#0f2942",
            bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#1e8449", lw=0.95, alpha=0.96))

    ax.set_yticks(yd)
    ax.set_yticklabels([r[0] for r in rows_d], fontsize=8.2)
    ax.set_xlabel("48-s out-of-cohort Relative MSE ($P = 100$), 95% CI")
    ax.set_title("D. Local spectra directly replace observed phase on $A_M$", loc="left", pad=8)
    ax.set_xlim(83.5, 111.5)
    ax.set_ylim(-2.15, len(rows_d) - 0.35)
    ax.grid(axis="x", alpha=0.22)

    fig.suptitle("Epoch Power Weighting Drives Apparent Phase Gains Over Mean Power Spectra",
                 fontsize=11.8, fontweight="bold", y=0.992)
    save_both(fig, "FIG2_V18_AVERAGING_AND_REDUNDANCY")


def make_fig4_v18():
    """Laser-focused Figure 4:
      A: Real EEG 48-s scatter of (A_M - A_N) vs. covariance-identity 1st-order Taylor prediction (r=0.974 / 0.984)
      B: Gaussian spectral nulls (stationary real-PSD null & parametric regimes incl. realized constant power)
      C: 50-repeat 2x2 phase-randomization factorial
      D: Coherent (C_1) vs. Incoherent (C_1_bar) operator matching double dissociation
    """
    v36 = pd.read_csv(os.path.join(RES_V13, "V36_SHAPLEY_RAW.csv"))
    u45 = pd.read_csv(os.path.join(RES_V13, "V45_UNIFIED_PRIMARY_BOOTSTRAP.csv"))
    v33 = pd.read_csv(os.path.join(RES_V13, "V33_GENERALITY_STRESS_TESTS.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.5))
    plt.subplots_adjust(wspace=0.35, hspace=0.40)

    # Panel A: Real EEG scatter plot of observed (A_M - A_N) vs 1st-order Taylor prediction
    ax = axes[0, 0]
    r48 = v36[v36.n_epochs == 12].copy()
    r48["dA_emp"] = r48["A_M"] - r48["A_N"]
    td = r48[r48.dataset == "tdbrain"]
    do = r48[r48.dataset == "dortmund"]
    r_td = np.corrcoef(td["dA_emp"], td["dA_taylor_F1p"])[0, 1]
    r_do = np.corrcoef(do["dA_emp"], do["dA_taylor_F1p"])[0, 1]
    pct_td = 100.0 * (td["dA_emp"] > 0).mean()
    pct_do = 100.0 * (do["dA_emp"] > 0).mean()

    ax.axhline(0, color="#666", lw=0.7, ls=":")
    ax.axvline(0, color="#666", lw=0.7, ls=":")
    ax.scatter(td["dA_taylor_F1p"], td["dA_emp"], s=11, alpha=0.38, color="#2471a3", edgecolors="none",
               label=f"TDBRAIN ($n=570$, $r={r_td:.4f}$, {pct_td:.1f}% $>0$)")
    ax.scatter(do["dA_taylor_F1p"], do["dA_emp"], s=11, alpha=0.38, color="#e67e22", edgecolors="none",
               label=f"Dortmund ($n=606$, $r={r_do:.4f}$, {pct_do:.1f}% $>0$)")
    lims = [-0.055, 0.255]
    ax.plot(lims, lims, color="#111", lw=1.2, ls="--", alpha=0.85, label="Identity ($y = x$)")
    ax.text(0.97, 0.06,
            "Exact covariance identity (Eq. 4):\n"
            "$\\rho_M - \\rho_N = \\mathrm{Cov}_e(E_e, \\rho_e) / \\bar{E}$\n"
            "Mean $A_M - A_N$: +0.023 (TD), +0.032 (DO)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.28", fc="#fef9e7", ec="#b7950b", lw=0.9))
    ax.set_xlabel("1st-order Taylor covariance prediction $F'_1(|\\rho_N|)\\,\\Delta|\\rho|$")
    ax.set_ylabel("Observed 48-s inflation $A_M - A_N$")
    ax.set_title("A. Covariance identity predicts real-EEG inflation ($N=1{,}176$)", loc="left", pad=8)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.4, markerscale=1.8)

    # Panel B: Gaussian Spectral Nulls (Subject-Matched & Parametric Regimes, Realized Const-Power)
    ax = axes[0, 1]
    regimes = [
        "Real-PSD\nStationary\n($R=10$)",
        "Parametric\nStationary",
        "Power–BW\nCoupled\nBursting",
        "Realized\nConst.-Pow\nBW Drift",
        "Realized\nConst.-Pow\nFreq Drift",
    ]
    gm_r = [0.11, -1.08, 4.80, -0.01, -0.06]
    dg_r = [0.04, -0.07, 5.31, -0.04, 0.06]
    xb = np.arange(len(regimes))
    wb = 0.34
    ax.axhline(0, color="#333", lw=0.9, ls=":")
    ax.bar(xb - wb / 2, gm_r, wb, color="#e67e22", alpha=0.86, label="Mean-PSD phase gain $G_M$ (%)")
    ax.bar(xb + wb / 2, dg_r, wb, color="#c0392b", alpha=0.88, label="Averaging effect $\\Delta G_{M\\to E}$ (pp)")
    for i, (v1, v2) in enumerate(zip(gm_r, dg_r)):
        ax.text(i - wb / 2, v1 + (0.18 if v1 >= 0 else -0.22), f"{v1:+.2f}", ha="center",
                va="bottom" if v1 >= 0 else "top", fontsize=7.2, fontweight="bold", color="#a04000")
        ax.text(i + wb / 2, v2 + (0.18 if v2 >= 0 else -0.22), f"{v2:+.2f}", ha="center",
                va="bottom" if v2 >= 0 else "top", fontsize=7.2, fontweight="bold", color="#922b21")
    ax.text(0.97, 0.96,
            "Realized constant-power audit:\n$\\max|A_M - A_N| = 3.3\\times 10^{-16}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec="#7f8c8d", lw=0.85))
    ax.set_xticks(xb)
    ax.set_xticklabels(regimes, fontsize=7.8)
    ax.set_ylabel("48-s out-of-sample effect (% / pp)")
    ax.set_title("B. Gaussian spectral nulls (prescribed 2nd-order structure)", loc="left", pad=8)
    ax.set_ylim(-2.1, 7.6)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.4)

    # Panel C: 50-repeat 2x2 Phase-Randomization Factorial (48 s)
    ax = axes[1, 0]
    cells = ["Null A $\\to$\nNull B ($NN$)", "Real A $\\to$\nNull B ($RN$)", "Null A $\\to$\nReal B ($NR$)", "Real A $\\to$\nReal B ($RR$)"]
    dg_c = [2.81, 4.28, 6.10, 9.35]
    dg_lo = [2.81 - 1.46, 4.28 - 3.61, 6.10 - 4.57, 9.35 - 5.52]
    dg_hi = [4.01 - 2.81, 5.04 - 4.28, 7.32 - 6.10, 13.40 - 9.35]
    ge_c = [-0.19, -0.24, -0.16, -0.11]
    xc = np.arange(4)
    cols_c = ["#5dade2", "#2e86c1", "#2874a6", "#c0392b"]
    ax.axhline(0, color="#333", lw=0.9, ls=":")
    ax.bar(xc, dg_c, width=0.52, color=cols_c, alpha=0.87, label="Averaging effect $\\Delta G_{M\\to E}$ (pp)")
    ax.errorbar(xc, dg_c, yerr=[dg_lo, dg_hi], fmt="none", ecolor="#111", elinewidth=1.25, capsize=3.3)
    ax.plot(xc, ge_c, color="#1e8449", marker="s", lw=1.8, ms=5.5, ls="--", label="Residual phase gain $G_E$ (%)")
    for i, (v, h) in enumerate(zip(dg_c, dg_hi)):
        ax.text(i, v + h + 0.35, f"+{v:.2f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=cols_c[i])
    ax.text(0.03, 0.96,
            "Factorial contrast decomposition (pp):\n"
            "  $9.35 = 2.81\\,(NN) + 1.47\\,(\\text{Real A})$\n"
            "  $\\quad\\;\\; + 3.29\\,(\\text{Real B}) + 1.79\\,(\\text{Interaction})$",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.28", fc="#f8f9fa", ec="#34495e", lw=0.85))
    ax.set_xticks(xc)
    ax.set_xticklabels(cells, fontsize=8.0)
    ax.set_ylabel("48-s effect, 2.5th–97.5th pct / 95% CI (pp / %)")
    ax.set_title("C. 50-repeat $2\\times 2$ phase-randomization factorial", loc="left", pad=8)
    ax.set_ylim(-1.8, 16.6)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", bbox_to_anchor=(0.015, 0.72), frameon=True, framealpha=0.95, fontsize=7.4)

    # Panel D (NEW): Coherent (C_1) vs Incoherent (C_1_bar) Operator Matching Double Dissociation
    ax = axes[1, 1]
    d48 = u45[u45.scope == "dur_48s"].set_index("metric")
    inc48 = v33[(v33.condition == "2_Incoherent_Target_C1") & (v33.duration_s == 48)].iloc[0]

    # Group 1 (Coherent C1): A_M, A_N, A_E (matched), A_mag (mismatched)
    # Group 2 (Incoherent C1_bar): A_M, A_N (mismatched), A_mag (matched)
    coh_data = [
        ("Mean PSD\n($A_M$)", 100 * d48.loc["G_M", "point"], 100 * (d48.loc["G_M", "point"] - d48.loc["G_M", "ci_lo"]),
         100 * (d48.loc["G_M", "ci_hi"] - d48.loc["G_M", "point"]), "#c0392b", False),
        ("Norm. PSD\n($A_N$)", 100 * d48.loc["G_N", "point"], 100 * (d48.loc["G_N", "point"] - d48.loc["G_N", "ci_lo"]),
         100 * (d48.loc["G_N", "ci_hi"] - d48.loc["G_N", "point"]), "#2471a3", False),
        ("Coherent\n($A_E$)*", 100 * d48.loc["G_E", "point"], 100 * (d48.loc["G_E", "point"] - d48.loc["G_E", "ci_lo"]),
         100 * (d48.loc["G_E", "ci_hi"] - d48.loc["G_E", "point"]), "#1e8449", True),
        ("Incoh.\n($A_{\\mathrm{mag}}$)", 100 * d48.loc["G_Mag", "point"], 100 * (d48.loc["G_Mag", "point"] - d48.loc["G_Mag", "ci_lo"]),
         100 * (d48.loc["G_Mag", "ci_hi"] - d48.loc["G_Mag", "point"]), "#d4ac0d", False),
    ]
    inc_data = [
        ("Mean PSD\n($A_M$)", 100 * inc48["G_M"], 100 * (inc48["G_M"] - inc48["G_M_lo"]),
         100 * (inc48["G_M_hi"] - inc48["G_M"]), "#c0392b", False),
        ("Norm. PSD\n($A_N$)", 100 * inc48["G_N"], 100 * (inc48["G_N"] - inc48["G_N_lo"]),
         100 * (inc48["G_N_hi"] - inc48["G_N"]), "#2471a3", False),
        ("Incoh.\n($A_{\\mathrm{mag}}$)*", 100 * inc48["G_A"], 100 * (inc48["G_A"] - inc48["G_A_lo"]),
         100 * (inc48["G_A_hi"] - inc48["G_A"]), "#1e8449", True),
    ]

    xs_coh = np.array([0.0, 0.95, 1.90, 2.85])
    xs_inc = np.array([4.35, 5.30, 6.25])
    ax.axhline(0, color="#333", lw=0.9, ls=":")
    ax.axvline(3.60, color="#7f8c8d", lw=1.0, ls="--", alpha=0.7)

    for x, (lab, pt, el, eh, col, matched) in zip(xs_coh, coh_data):
        ax.bar(x, pt, width=0.68, color=col, alpha=0.88, edgecolor="#111" if matched else "none", lw=1.3)
        ax.errorbar(x, pt, yerr=[[el], [eh]], fmt="none", ecolor="#111", elinewidth=1.2, capsize=2.8)
        ax.text(x, pt + eh + 0.45, f"{pt:+.2f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)

    for x, (lab, pt, el, eh, col, matched) in zip(xs_inc, inc_data):
        ax.bar(x, pt, width=0.68, color=col, alpha=0.88, edgecolor="#111" if matched else "none", lw=1.3)
        ax.errorbar(x, pt, yerr=[[el], [eh]], fmt="none", ecolor="#111", elinewidth=1.2, capsize=2.8)
        ax.text(x, pt + eh + 0.45, f"{pt:+.2f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)

    ax.text(1.42, 18.6, "Coherent target $C_1 = |\\frac{1}{n}\\sum_e c_e|$", ha="center", va="top",
            fontsize=8.0, fontweight="bold", color="#1b4f72",
            bbox=dict(boxstyle="round,pad=0.22", fc="#eef6fc", ec="#2471a3", lw=0.8))
    ax.text(5.30, 18.6, "Incoherent target $\\bar{C}_1 = \\frac{1}{n}\\sum_e |c_e|$", ha="center", va="top",
            fontsize=8.0, fontweight="bold", color="#145a32",
            bbox=dict(boxstyle="round,pad=0.22", fc="#eafaf1", ec="#1e8449", lw=0.8))
    ax.text(5.80, 12.2, "$A_N$ leaves +2.62%\nuntil operator $A_{\\mathrm{mag}}$\nmatches $\\bar{C}_1$ ($-$0.40%)",
            ha="center", va="top", fontsize=7.15, color="#145a32",
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#1e8449", lw=0.8, alpha=0.96))

    all_x = np.concatenate([xs_coh, xs_inc])
    all_labs = [d[0] for d in coh_data] + [d[0] for d in inc_data]
    ax.set_xticks(all_x)
    ax.set_xticklabels(all_labs, fontsize=7.3)
    ax.set_ylabel("48-s incremental phase MSE reduction, 95% CI (%)")
    ax.set_title("D. Invariance & operator matching across target definitions", loc="left", pad=8)
    ax.set_xlim(-0.55, 6.95)
    ax.set_ylim(-3.8, 19.6)
    ax.grid(axis="y", alpha=0.22)

    fig.suptitle("When Spectral Averaging Creates Apparent Phase Gains and Which Operators Remove Them",
                 fontsize=11.6, fontweight="bold", y=0.992)
    save_both(fig, "FIG4_V18_MECHANISM_AND_OPERATOR")


def make_fig_s1_transplantation():
    """Supplementary Figure S1: Cross-subject spectral transplantation across both cohorts and channels."""
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    groups = ["TDBRAIN\nO1 ($n=575$)", "TDBRAIN\nO2 ($n=575$)", "Dortmund\nO1 ($n=608$)", "Dortmund\nO2 ($n=608$)"]
    dom = [65.86, 68.68, 65.21, 68.01]
    dom_lo = [65.86 - 62.62, 68.68 - 65.41, 65.21 - 62.08, 68.01 - 64.85]
    dom_hi = [68.97 - 65.86, 71.74 - 68.68, 68.31 - 65.21, 71.16 - 68.01]
    red = [58.45, 61.36, 58.51, 61.06]
    red_lo = [58.45 - 52.94, 61.36 - 56.21, 58.51 - 53.17, 61.06 - 56.10]
    red_hi = [63.40 - 58.45, 65.91 - 61.36, 63.28 - 58.51, 65.55 - 61.06]
    xd = np.arange(4)
    wd = 0.34
    ax.axhline(50.0, color="#7f8c8d", lw=1.0, ls="--", label="Equal dominance probability (50%, blue bars only)")
    ax.bar(xd - wd / 2, dom, wd, color="#1f5c99", alpha=0.87, label="Spectral dominance (%)")
    ax.errorbar(xd - wd / 2, dom, yerr=[dom_lo, dom_hi], fmt="none", ecolor="#111", elinewidth=1.25, capsize=3.2)
    ax.bar(xd + wd / 2, red, wd, color="#1e8449", alpha=0.87, label="Distance reduction (%)")
    ax.errorbar(xd + wd / 2, red, yerr=[red_lo, red_hi], fmt="none", ecolor="#111", elinewidth=1.25, capsize=3.2)
    for i in range(4):
        ax.text(i - wd / 2, dom[i] + dom_hi[i] + 1.0, f"{dom[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1b4f72")
        ax.text(i + wd / 2, red[i] + red_hi[i] + 1.0, f"{red[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#145a32")
    ax.set_xticks(xd)
    ax.set_xticklabels(groups, fontsize=8.8)
    ax.set_ylabel("Percentage, 95% two-way cluster CI (%)")
    ax.set_title("Cross-subject spectral transplantation ($X_{A\\leftarrow B}(f) = |X_A(f)|e^{i\\angle X_B(f)}$)", loc="left", pad=9)
    ax.set_ylim(0, 84.0)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.2)
    save_both(fig, "FIG_S1_V18_TRANSPLANTATION")


if __name__ == "__main__":
    import sys
    if "--fig-s1-only" in sys.argv:
        make_fig_s1_transplantation()
    else:
        make_fig1_v18()
        make_fig2_v18()
        make_fig4_v18()
        make_fig_s1_transplantation()
    print("ALL v18 PUBLICATION FIGURES GENERATED.", flush=True)
