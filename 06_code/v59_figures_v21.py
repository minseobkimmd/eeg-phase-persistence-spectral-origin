# -*- coding: utf-8 -*-
"""v59 De-cluttered publication Figures 1-3 for Manuscript v21 (NeuroImage):
  - FIG1_V21_NONIDENTIFIABILITY.pdf/.png  (larger core formulas in 1D, ~35% less box text)
  - FIG2_V21_UNIFIED_INTERVENTION.pdf/.png (removed redundant 2D text box, tighter callouts)
  - FIG3_V21_EXTERNAL_PREDICTION.pdf/.png  (simplified legends & panel annotations)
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
    "font.size": 9.2,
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


def make_fig1_v21():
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
    ax.plot(f, SA / norm_fac, color="#2471a3", lw=2.6, label="Recording A ($6\\,x_a + 6\\,x_b$)")
    ax.plot(f, SB / norm_fac, color="#e67e22", lw=1.8, ls="--", label="Recording B ($9\\sqrt{2/3}\\,x_a + 3\\sqrt{2}\\,x_b$)")
    rel_err = np.max(np.abs(demo["SA"] - demo["SB"])) / np.max(demo["SA"])
    ax.text(0.97, 0.72,
            f"$\\bar{{S}}_A(f) \\equiv \\bar{{S}}_B(f)$\nmax rel. diff = {rel_err:.1e}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.28", fc="#f8f9fa", ec="#7f8c8d", lw=0.9))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean PSD $\\bar{S}(f)$ (peak-normalized)")
    ax.set_title("A   Identical arithmetic mean PSD on real EEG", loc="left", pad=8)
    ax.set_xlim(5, 16)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)

    # Panel B
    ax = axes[0, 1]
    ax.plot(cyc, demo["CA"], color="#2471a3", lw=2.2, label=f"Observed $C_A$ ({demo['CA'].mean():.3f})")
    ax.plot(cyc, demo["CB"], color="#e67e22", lw=2.2, label=f"Observed $C_B$ ({demo['CB'].mean():.3f})")
    ax.plot(cyc, demo["AEA"], color="#2471a3", lw=1.6, ls="--", alpha=0.85, label=f"Epoch-wise $A_{{E,A}}$ ({demo['AEA'].mean():.3f})")
    ax.plot(cyc, demo["AEB"], color="#e67e22", lw=1.6, ls="--", alpha=0.85, label=f"Epoch-wise $A_{{E,B}}$ ({demo['AEB'].mean():.3f})")
    ax.plot(cyc, demo["AMA"], color="#c0392b", lw=1.6, ls=":", label=f"Mean-PSD $A_M$ ({demo['AMA'].mean():.3f})")
    ax.set_xlabel("Lag (cycles at 10 Hz)")
    ax.set_ylabel("Phase autocorrelation $C_1(k)$")
    ax.set_title("B   Divergent real pACF despite identical mean PSD", loc="left", pad=8)
    ax.set_xlim(0.5, 5.0)
    ax.set_ylim(0.10, 0.96)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel C
    ax = axes[1, 0]
    ax.plot(f, qA, color="#2471a3", lw=2.2, label="$\\bar{q}_A = \\frac{1}{2}q_a + \\frac{1}{2}q_b$")
    ax.plot(f, qB, color="#e67e22", lw=2.2, label="$\\bar{q}_B = \\frac{3}{4}q_a + \\frac{1}{4}q_b$")
    ax.fill_between(f, qA, qB, color="#e67e22", alpha=0.14)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized filtered density $\\bar{q}(f)$")
    ax.set_title("C   Epoch-normalized mean $\\bar{q}(f)$ separates A and B", loc="left", pad=8)
    ax.set_xlim(6.5, 14.8)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)

    ins = ax.inset_axes([0.64, 0.42, 0.34, 0.48])
    vals = [pairs["dC_real"].mean(), pairs["dC_AM"].mean(), pairs["dC_AN"].mean(), pairs["dC_AE"].mean()]
    cols = ["#34495e", "#c0392b", "#2471a3", "#1e8449"]
    labs = ["Real\n$\\Delta C$", "$A_M$", "$A_N$", "$A_E$"]
    ins.bar(range(4), vals, color=cols, alpha=0.86, width=0.60)
    ins.axhline(0, color="#333", lw=0.7)
    ins.set_xticks(range(4))
    ins.set_xticklabels(labs, fontsize=7.2)
    ins.set_ylabel("Mean $C_B - C_A$", fontsize=7.1)
    ins.set_title("200 EEG pairs (189/200 $>$ 0)", fontsize=7.1, fontweight="bold")
    ins.set_ylim(-0.01, 0.116)
    for i, v in enumerate(vals):
        ins.text(i, v + 0.004, f"{v:.3f}" if abs(v) > 1e-6 else "0.000", ha="center", va="bottom", fontsize=6.7, fontweight="bold")

    # Panel D: Crisp publication cards (white fill + hairline border + thin colored accent stripe)
    ax = axes[1, 1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("D   Branching spectral representations", loc="left", pad=8)

    def node(x, y, w, h, text, accent, lw=0.95, fs=9.4, bold=False, stripe_h=0.18):
        r = patches.Rectangle((x, y), w, h, facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=lw, zorder=2)
        ax.add_patch(r)
        s = patches.Rectangle((x, y + h - stripe_h), w, stripe_h, facecolor=accent, edgecolor=accent, linewidth=0.0, zorder=3)
        ax.add_patch(s)
        ax.text(x + w / 2, y + (h - stripe_h) / 2, text, ha="center", va="center",
                fontsize=fs, color="#1e293b", fontweight="bold" if bold else "normal", linespacing=1.30, zorder=4)

    def arrow(x1, y1, x2, y2, col="#475569"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.24", color=col, lw=1.2),
                    zorder=1)

    # Top root
    node(1.40, 8.28, 7.20, 1.48,
         "Epoch spectra $(\\{W_e\\})_{e=1}^{n}$,    $W_e = T\\,E_e\\,q_e$",
         "#2c3e50", fs=9.7)

    # Left branch: Mean PSD
    arrow(3.30, 8.28, 1.90, 7.12, "#b03a2e")
    node(0.10, 5.42, 3.60, 1.66,
         "Mean PSD\n$\\bar{S} = \\frac{1}{n}\\sum_e W_e$",
         "#b03a2e", fs=9.5)

    arrow(1.90, 5.42, 1.90, 4.14, "#b03a2e")
    node(0.10, 2.42, 3.60, 1.66,
         "$A_M$ (+9.24%)\n$\\rho_M = \\sum_e w_e \\rho_e$",
         "#b03a2e", fs=9.5)

    # Right branch: Maximal invariant
    arrow(6.70, 8.28, 6.92, 7.12, "#1f5c99")
    node(4.05, 5.42, 5.75, 1.66,
         "Maximal invariant  $\\mu = \\frac{1}{n}\\sum_e \\delta_{q_e}$\n$T(\\{W_e\\}) = F(\\mu)$",
         "#1f5c99", fs=9.4)

    # Two sub-branches from mu
    arrow(5.40, 5.42, 5.40, 4.14, "#2471a3")
    node(4.05, 2.42, 2.70, 1.66,
         "1st moment $\\bar{q}$\n$A_N$ (+0.02%)",
         "#2471a3", fs=9.2)

    arrow(8.42, 5.42, 8.42, 4.14, "#1e8449")
    node(7.05, 2.42, 2.75, 1.66,
         "$\\int \\Phi(\\rho_q)\\,d\\mu$\n$A_E$ ($-$0.11%)",
         "#1e8449", fs=9.2)

    # Bottom banner: clean core identity
    node(0.25, 0.35, 9.45, 1.50,
         "$\\rho_M(k) - \\rho_N(k) = \\mathrm{Cov}_e\\!\\left(E_e,\\; \\rho_e(k)\\right) \\;/\\; \\bar{E}$",
         "#b7950b", fs=10.3)

    save_both(fig, "FIG1_V21_NONIDENTIFIABILITY")


def make_fig2_v21():
    u45 = pd.read_csv(os.path.join(RES_V13, "V45_UNIFIED_PRIMARY_BOOTSTRAP.csv"))
    expD = pd.read_csv(os.path.join(RES_V13, "V42_EXP_D_EXTENDED_ALPHA.csv"))
    expE = pd.read_csv(os.path.join(RES_V13, "V42_EXP_E_GAIN_INTERVENTION.csv"))

    d48 = u45[u45.scope == "dur_48s"].set_index("metric")

    def g(m, scale=100.0):
        r = d48.loc[m]
        pt = scale * r["point"]
        return pt, pt - scale * r["ci_lo"], scale * r["ci_hi"] - pt

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.6))
    plt.subplots_adjust(wspace=0.38, hspace=0.40)

    # Panel A: Unified phase-preserving amplitude transformation
    ax = axes[0, 0]
    x_idx = np.arange(6)
    x_labs = [
        "Equalized\n($\\alpha=1,\\,\\sigma=0$)",
        "Original\n($\\alpha=0,\\,\\sigma=0$)",
        "$\\sigma=0.25$",
        "$\\sigma=0.50$",
        "$\\sigma=0.75$",
        "$\\sigma=1.00$",
    ]
    gm_seq = np.concatenate([[0.0217], 100.0 * expE["G_M_mean"].to_numpy()])
    gm_sd = np.concatenate([[0.0], 100.0 * expE["G_M_sd"].to_numpy()])
    gn_seq = np.full(6, 0.0217)
    ge_seq = np.full(6, -0.1099)

    ax.axhline(0, color="#333", lw=0.9, ls=":")
    ax.axvline(0.5, color="#7f8c8d", lw=0.9, ls="--", alpha=0.65)
    ax.errorbar(x_idx[1:], gm_seq[1:], yerr=gm_sd[1:], color="#c0392b", marker="o", lw=2.2, ms=6.2, capsize=3.4,
                label="Mean PSD ($G_M$; mean $\\pm$ SD)")
    ax.plot(x_idx[:2], gm_seq[:2], color="#c0392b", lw=1.7, ls=":", alpha=0.8)
    ax.plot(x_idx[0], gm_seq[0], marker="o", color="#2471a3", ms=7.2, zorder=5)
    ax.plot(x_idx, gn_seq, color="#2471a3", marker="^", ls="--", lw=1.7, ms=5.5, label="Normalized PSD ($G_N$: invariant)")
    ax.plot(x_idx, ge_seq, color="#1e8449", marker="s", ls="-.", lw=1.7, ms=5.2, label="Epoch-wise analytic ($G_E$: invariant)")

    for i, (v, sd) in enumerate(zip(gm_seq, gm_sd)):
        col_t = "#1b4f72" if i == 0 else "#922b21"
        y_off = v + sd + 0.95 if i > 0 else v + 1.35
        ax.text(i, y_off, f"+{v:.2f}%" if i <= 1 else f"+{v:.1f}%", ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color=col_t)

    ax.text(0.03, 0.72,
            "$x'_e(t) = E_e^{-\\alpha/2} e^{\\sigma z_e} x_e(t)$\nPhases, $P$, and target fixed",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.26", fc="#fef9e7", ec="#b7950b", lw=0.9))

    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labs, fontsize=7.8)
    ax.set_ylabel("48-s apparent phase gain (%)")
    ax.set_title("A   Phase-preserving amplitude rescaling controls apparent gain", loc="left", pad=8)
    ax.set_xlim(-0.45, 5.45)
    ax.set_ylim(-2.6, 31.8)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.6)

    # Panel B: Continuous normalization path alpha in [-1, 2]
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
                label="Apparent phase gain $G(\\alpha)$")
    ax.errorbar(al + 0.03, g2, yerr=[g2_lo, g2_hi], color="#1e8449", marker="s", ls="--", lw=1.8, ms=4.9, capsize=2.8,
                label="Spectral gain over phase $G_{P\\to A_\\alpha}$")
    ax.annotate("$\\alpha = 1.00$: +0.02%\nPeak ($\\alpha = 0.75$): +10.6%",
                xy=(1.0, 0.02), xytext=(-0.05, -26.0),
                arrowprops=dict(arrowstyle="->", color="#2471a3", lw=1.2),
                fontsize=7.8, fontweight="bold", color="#1b4f72",
                bbox=dict(boxstyle="round,pad=0.25", fc="#eef6fc", ec="#2471a3", lw=0.85))
    ax.set_xlabel("Normalization exponent $\\alpha$ in $w_e(\\alpha) \\propto E_e^{1-\\alpha}$")
    ax.set_ylabel("48-s out-of-cohort MSE gain, 95% CI (%)")
    ax.set_title("B   Continuous normalization path $\\alpha \\in [-1, 2]$ ($\\sigma = 0$)", loc="left", pad=8)
    ax.set_xlim(-1.18, 2.18)
    ax.set_ylim(-37.0, 32.0)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=7.6)

    # Panel C: Five spectral baselines + ultra-compact Shapley badge
    ax = axes[1, 0]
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
    ax.text(0.97, 0.08,
            f"Shapley: Weighting $+{100*dw['point']:.2f}$ | Order ${100*dn['point']:+.2f}$ pp",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.7, fontweight="bold", color="#2c3e50",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec="#34495e", lw=0.85))
    ax.set_yticks(yp)
    ax.set_yticklabels([x[0] for x in items], fontsize=8.3)
    ax.set_xlabel("48-s incremental phase MSE reduction, 95% CI (%)")
    ax.set_title("C   Comparison across five spectral baselines", loc="left", pad=8)
    ax.set_xlim(-3.2, 17.5)
    ax.grid(axis="x", alpha=0.22)

    # Panel D: Direct Relative MSE comparison (clean, zero redundant bottom text box!)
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
    ax.axhspan(0.55, 3.45, color="#eafaf1", alpha=0.55, zorder=0)

    for y, (lab, key, col, mk) in zip(yd, rows_d):
        pt, el, eh = g(key, scale=1.0)
        if key == "RelMSE_P":
            ax.plot(pt, y, marker=mk, color=col, ms=6.8, zorder=4)
            ax.text(pt + 0.65, y, f"{pt:.2f}", va="center", ha="left", fontsize=8.1, fontweight="bold", color=col)
        else:
            ax.errorbar(pt, y, xerr=[[el], [eh]], fmt=mk, color=col, ecolor=col,
                        ms=6.4, lw=1.65, capsize=3.0, zorder=4)
            ax.text(pt + eh + 0.45, y, f"{pt:.2f}", va="center", ha="left", fontsize=8.1, fontweight="bold", color=col)

    ax.set_yticks(yd)
    ax.set_yticklabels([r[0] for r in rows_d], fontsize=8.3)
    ax.set_xlabel("48-s out-of-cohort Relative MSE ($P = 100$), 95% CI")
    ax.set_title("D   Direct spectral replacement on relative MSE scale", loc="left", pad=8)
    ax.set_xlim(83.5, 111.5)
    ax.set_ylim(-0.75, len(rows_d) - 0.35)
    ax.grid(axis="x", alpha=0.22)

    save_both(fig, "FIG2_V21_UNIFIED_INTERVENTION")


def make_fig3_v21():
    u45 = pd.read_csv(os.path.join(RES_V13, "V45_UNIFIED_PRIMARY_BOOTSTRAP.csv"))
    v37_sup = pd.read_csv(os.path.join(RES_V13, "V37_TEMPORAL_SUPPORT_CONTROLS.csv"))
    v37_hk = pd.read_csv(os.path.join(RES_V13, "V37_HIGH_K_SURROGATE_SEPARATION.csv"))

    d48 = u45[u45.scope == "dur_48s"].set_index("metric")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    plt.subplots_adjust(wspace=0.34, hspace=0.38)

    # Panel A: Out-of-cohort Q^2 at 48 s
    ax = axes[0, 0]
    models = [
        ("Direct phase ($P$)", "Q2_P", "#7f8c8d", "o"),
        ("Mean PSD ($A_M$)", "Q2_M", "#c0392b", "v"),
        ("Surrogate ($S_{19}$)", "Q2_S", "#2471a3", "D"),
        ("Normalized PSD ($A_N$)", "Q2_N", "#2980b9", "^"),
        ("Local spectrum ($A_E$)", "Q2_E", "#1e8449", "s"),
    ]
    yp = np.arange(len(models))[::-1]
    for y, (lab, key, col, mk) in zip(yp, models):
        r1 = d48.loc[f"{key}_TD2DO"]
        r2 = d48.loc[f"{key}_DO2TD"]
        ax.errorbar(r1["point"], y + 0.14, xerr=[[r1["point"] - r1["ci_lo"]], [r1["ci_hi"] - r1["point"]]],
                    fmt=mk, color=col, ecolor=col, ms=6.2, lw=1.6, capsize=3.0)
        ax.errorbar(r2["point"], y - 0.14, xerr=[[r2["point"] - r2["ci_lo"]], [r2["ci_hi"] - r2["point"]]],
                    fmt=mk, color=col, mfc="white", mew=1.5, ecolor=col, ms=6.2, lw=1.4, ls="--", capsize=3.0)
        ax.text(r1["ci_hi"] + 0.004, y + 0.14, f"{r1['point']:.3f}", va="center", ha="left", fontsize=7.4, color=col, fontweight="bold")
        ax.text(r2["ci_hi"] + 0.004, y - 0.14, f"{r2['point']:.3f}", va="center", ha="left", fontsize=7.4, color=col)

    h_fill = plt.Line2D([], [], color="#333", marker="o", ls="none", ms=6.0, label="Dortmund test")
    h_open = plt.Line2D([], [], color="#333", marker="o", mfc="white", mew=1.5, ls="none", ms=6.0, label="TDBRAIN test")
    ax.legend(handles=[h_fill, h_open], loc="lower left", frameon=True, framealpha=0.95, fontsize=7.8)
    ax.set_yticks(yp)
    ax.set_yticklabels([m[0] for m in models], fontsize=8.3)
    ax.set_xlabel("Out-of-cohort $Q^2$ at 48 s, 95% CI")
    ax.set_title("A   External $Q^2$ across models", loc="left", pad=8)
    ax.set_xlim(0.60, 0.785)
    ax.set_ylim(-1.05, len(models) - 0.45)
    ax.grid(axis="x", alpha=0.22)

    # Panel B: Duration scaling (4-48 s)
    ax = axes[0, 1]
    durs = np.array([4, 8, 16, 32, 48])

    def get_series(m):
        pts, el, eh = [], [], []
        for d in durs:
            r = u45[(u45.scope == f"dur_{d}s") & (u45.metric == m)].iloc[0]
            p = 100.0 * r["point"]
            pts.append(p); el.append(p - 100.0 * r["ci_lo"]); eh.append(100.0 * r["ci_hi"] - p)
        return np.array(pts), np.array(el), np.array(eh)

    ax.axhline(0, color="#333", lw=0.9, ls=":")
    pt1, el1, eh1 = get_series("G_P_to_E")
    pt2, el2, eh2 = get_series("G_E")
    ax.errorbar(durs - 0.5, pt1, yerr=[el1, eh1], color="#1e8449", marker="s", lw=2.0, ms=6.0, capsize=3.2,
                label="Local spectrum over phase ($G_{P\\to E}$)")
    ax.errorbar(durs + 0.5, pt2, yerr=[el2, eh2], color="#c0392b", marker="o", ls="--", lw=1.8, ms=5.8, capsize=3.2,
                label="Add phase onto $A_E$ ($G_E$)")
    for d, v1, h1 in zip(durs, pt1, eh1):
        ax.text(d - 0.5, v1 + h1 + 0.45, f"+{v1:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#145a32")
    ax.set_xticks(durs)
    ax.set_xlabel("Recording duration (s)")
    ax.set_ylabel("Out-of-cohort MSE reduction, 95% CI (%)")
    ax.set_title("B   Spectral replacement vs. phase restoration", loc="left", pad=8)
    ax.set_ylim(-3.2, 20.5)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.8)

    # Panel C: K=1,000 surrogate comparison (clean concise legend)
    ax = axes[1, 0]
    hk48 = v37_hk[v37_hk.duration_s == 48]
    hk4 = v37_hk[v37_hk.duration_s == 4]
    r48 = np.corrcoef(hk48["A_E"], hk48["abs_E_C"])[0, 1]
    r4 = np.corrcoef(hk4["A_E"], hk4["abs_E_C"])[0, 1]
    ax.scatter(hk4["abs_E_C"], hk4["A_E"], s=26, alpha=0.55, color="#85929e", marker="^",
               label=f"4 s ($r = {r4:.3f}$)")
    ax.scatter(hk48["abs_E_C"], hk48["A_E"], s=34, alpha=0.88, color="#1e8449", edgecolors="white", lw=0.4,
               label=f"48 s ($r = {r48:.3f}$)")
    ax.plot([0.24, 0.90], [0.24, 0.90], color="#222", lw=1.0, ls="--", alpha=0.7, label="$y = x$")
    ax.set_xlabel("$K = 1{,}000$ surrogate $|\\mathbb{E}_\\theta[\\hat{C}]|$")
    ax.set_ylabel("Deterministic analytic $A_E$")
    ax.set_title("C   Gaussian approximation to phase marginalization", loc="left", pad=8)
    ax.set_xlim(0.24, 0.92)
    ax.set_ylim(0.24, 0.92)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.8)

    # Panel D: Matched temporal-support controls
    ax = axes[1, 1]
    conds = [
        ("1_Original_Valid_vs_FFT", "Original\n(Valid vs FFT)"),
        ("2_Circular_vs_FFT", "Matched circular\n(Circ vs FFT)"),
        ("3_Valid_vs_ValidFilteredAutocorr", "Matched valid\n(Valid vs $\\hat{\\rho}_{\\mathrm{valid}}$)"),
    ]
    xc = np.arange(3)
    wc = 0.25
    ax.axhline(0, color="#333", lw=0.9, ls=":")
    for off, (sc, m, lab, col) in [
        (-wc, ("pooled_all", "G_P_to_E", "Pooled $G_{P\\to E}$ (%)", "#27ae60")),
        (0.0, ("dur_48s", "G_P_to_E", "48 s $G_{P\\to E}$ (%)", "#145a32")),
        (+wc, ("dur_48s", "Delta_M_E", "48 s $\\Delta G$ (pp)", "#c0392b")),
    ]:
        pts, el, eh = [], [], []
        for ck, _ in conds:
            r = v37_sup[(v37_sup.condition == ck) & (v37_sup.scope == sc) & (v37_sup.metric == m)].iloc[0]
            p = 100.0 * r["point"]
            pts.append(p); el.append(p - 100.0 * r["ci_lo"]); eh.append(100.0 * r["ci_hi"] - p)
        ax.bar(xc + off, pts, width=wc, color=col, alpha=0.86, label=lab)
        ax.errorbar(xc + off, pts, yerr=[el, eh], fmt="none", ecolor="#111", elinewidth=1.15, capsize=2.8)
        for xi, p, he in zip(xc + off, pts, eh):
            ax.text(xi, p + he + 0.35, f"{p:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[1] for c in conds], fontsize=8.2)
    ax.set_ylabel("Out-of-cohort effect, 95% CI (% / pp)")
    ax.set_title("D   Matched temporal-support controls", loc="left", pad=8)
    ax.set_ylim(-1.8, 21.0)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.6)

    save_both(fig, "FIG3_V21_EXTERNAL_PREDICTION")


if __name__ == "__main__":
    make_fig1_v21()
    make_fig2_v21()
    make_fig3_v21()
    print("ALL v21 FIGURES GENERATED.", flush=True)
