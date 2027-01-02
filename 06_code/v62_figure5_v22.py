# -*- coding: utf-8 -*-
"""v62 Publication Figures for Manuscript v22 (NeuroImage):
  - FIG2_V22_UNIFIED_INTERVENTION.pdf/.png
      Same clean v21 layout, updated Panel B error bars from V61_UNIFIED_ALPHA_PATH.csv (seed=42).
  - FIG5_V22_DURATION_GRID_AND_EXTERNAL_RISK.pdf/.png
      Panel A: 5x5 chronological duration grid heatmap of Delta G(T_A, T_B) = G_M - G_E (pp),
               highlighting exact 0.00 pp at T_A = 4 s and monotonic growth to 9.35 pp at 48x48 s.
      Panel B: Exact out-of-cohort external prediction risk decomposition at 48 s (% of R_M,
               unified 5,000-draw 95% CIs): G_M = Term 1 (aggregation-error correction)
               + Term 2 (post-normalization residual) - Term 3 (quadratic variance penalty).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def make_fig2_v22():
    u45 = pd.read_csv(os.path.join(RES_V13, "V45_UNIFIED_PRIMARY_BOOTSTRAP.csv"))
    expD = pd.read_csv(os.path.join(RES_V13, "V61_UNIFIED_ALPHA_PATH.csv"))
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

    # Panel B: Continuous normalization path alpha in [-1, 2] (unified seed=42 CIs)
    ax = axes[0, 1]
    al = expD["alpha"].to_numpy()
    gp = expD["G_phase_pct"].to_numpy()
    gp_lo = gp - expD["G_phase_lo_pct"].to_numpy()
    gp_hi = expD["G_phase_hi_pct"].to_numpy() - gp
    g2 = expD["G_P_to_A_pct"].to_numpy()
    g2_lo = g2 - expD["G_P_to_A_lo_pct"].to_numpy()
    g2_hi = expD["G_P_to_A_hi_pct"].to_numpy() - g2
    ax.axhline(0, color="#333", lw=0.9, ls=":")
    ax.axvline(1.0, color="#2471a3", lw=1.2, ls="--", alpha=0.80)
    ax.errorbar(al, gp, yerr=[gp_lo, gp_hi], color="#c0392b", marker="o", lw=1.9, ms=5.3, capsize=2.8,
                label="Apparent phase gain $G(\\alpha)$")
    ax.errorbar(al + 0.03, g2, yerr=[g2_lo, g2_hi], color="#1e8449", marker="s", ls="--", lw=1.8, ms=4.9, capsize=2.8,
                label="Spectral gain over phase $G_{P\\to A_\\alpha}$")
    ax.annotate("Invariant ($\\alpha = 1.00$): +0.02%\nPeak acc. ($\\alpha = 0.75$): +10.6%",
                xy=(1.0, 0.02), xytext=(-0.10, -26.5),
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
        ("Arithmetic-mean PSD ($A_M$)", *g("G_M"), "#c0392b"),
        ("Power-weighted epoch ($A_W$)", *g("G_W"), "#a93226"),
        ("Geometric-mean PSD ($A_{\\mathrm{log}}$)", *g("G_L"), "#8e44ad"),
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

    # Panel D: Direct Relative MSE comparison
    ax = axes[1, 1]
    rows_d = [
        ("Direct phase ($P$)", "RelMSE_P", "#7f8c8d", "o"),
        ("Arithmetic-mean PSD ($A_M$)", "RelMSE_M", "#c0392b", "v"),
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

    save_both(fig, "FIG2_V22_UNIFIED_INTERVENTION")


def make_fig5_v22():
    grid = pd.read_csv(os.path.join(RES_V13, "V37_5X5_DURATION_GRID.csv"))
    ext = pd.read_csv(os.path.join(RES_V13, "V61_EXTERNAL_RISK_DECOMP.csv"))

    durs = [4, 8, 16, 32, 48]
    mat = np.zeros((5, 5), dtype=float)
    for _, r in grid.iterrows():
        i = durs.index(int(r["dur_A"]))
        j = durs.index(int(r["dur_B"]))
        mat[i, j] = 100.0 * r["Delta_G"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.0, 1.22]})
    plt.subplots_adjust(wspace=0.32)

    # Panel A: 5x5 duration grid heatmap of Delta G(T_A, T_B)
    ax = axes[0]
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=10.0, aspect="auto")
    for i in range(5):
        for j in range(5):
            v = mat[i, j]
            if abs(v) < 1e-9:
                v = 0.0
            tc = "white" if v >= 5.5 else "#1a1a1a"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9.0,
                    fontweight="bold" if (i == 0 or i == 4 or i == j) else "normal", color=tc)
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"{d} s" for d in durs])
    ax.set_yticks(range(5))
    ax.set_yticklabels([f"{d} s" for d in durs])
    ax.set_xlabel("Target duration $T_B$ (split B)")
    ax.set_ylabel("Predictor duration $T_A$ (split A)")
    ax.set_title("A   Aggregation effect $\\Delta G(T_A, T_B)$ across duration pairs", loc="left", pad=9)
    # Restore clean border around heatmap
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#555")
        sp.set_linewidth(0.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("$\\Delta G = G_M - G_E$ (pp)", fontsize=8.6)
    cb.ax.tick_params(labelsize=8.0)

    # Panel B: Exact out-of-cohort external risk decomposition at 48 s (% of R_M)
    ax = axes[1]
    sub = ext[(ext.ref == "A_N") & (ext.scope == "dur_48s")]
    dirs = [("TD2DO", "TDBRAIN $\\to$\nDortmund"), ("DO2TD", "Dortmund $\\to$\nTDBRAIN"), ("AVG", "Bidirectional\nMean")]
    terms = [
        ("T1_pct", "Term 1: Agg. correction ($-D^\\perp_{\\mathrm{tr}}$)", "#1f5c99", +1.0),
        ("T2_pct", "Term 2: Post-norm. residual ($\\varepsilon^\\perp_{\\mathrm{tr}}$)", "#2e86c1", +1.0),
        ("T3_pen_pct", "$-$Term 3: Variance penalty ($-\\hat{\\beta}_P^2 (P^\\perp_{\\mathrm{tr}})^2$)", "#95a5a6", -1.0),
        ("G_M_pct", "Net external gain $G_M$ ($= T_1^{(\\%)} + T_2^{(\\%)} - T_3^{(\\%)}$)", "#c0392b", +1.0),
    ]
    x = np.arange(len(dirs))
    w = 0.19
    offs = [-1.5 * w, -0.5 * w, +0.5 * w, +1.5 * w]
    ax.axhline(0, color="#333", lw=0.95)
    for (mk, lab, col, sgn), off in zip(terms, offs):
        pts, el, eh = [], [], []
        for dk, _ in dirs:
            r = sub[(sub.direction == dk) & (sub.metric == mk)].iloc[0]
            p = sgn * r["point_pct"]
            lo = sgn * r["ci_lo_pct"]
            hi = sgn * r["ci_hi_pct"]
            if lo > hi:
                lo, hi = hi, lo
            pts.append(p); el.append(p - lo); eh.append(hi - p)
        ax.bar(x + off, pts, width=w, color=col, alpha=0.88, label=lab)
        ax.errorbar(x + off, pts, yerr=[el, eh], fmt="none", ecolor="#111", elinewidth=1.15, capsize=2.6)
        for xi, p, h_u, h_l in zip(x + off, pts, eh, el):
            if p >= 0:
                ax.text(xi, p + h_u + 0.55, f"{p:+.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
            else:
                ax.text(xi, p - h_l - 0.70, f"{p:+.1f}%", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#566573")

    ax.set_xticks(x)
    ax.set_xticklabels([d[1] for d in dirs], fontsize=8.4)
    ax.set_ylabel("48-s out-of-cohort contribution (% of $R_M$, 95% CI)")
    ax.set_title("B   Exact external prediction risk decomposition (Sec. S4)", loc="left", pad=9)
    ax.set_ylim(-23.0, 31.5)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.96, fontsize=7.0, columnspacing=0.9, handlelength=1.4)

    save_both(fig, "FIG5_V22_DURATION_GRID_AND_EXTERNAL_RISK")


if __name__ == "__main__":
    make_fig2_v22()
    make_fig5_v22()
    print("ALL v22 FIGURES GENERATED.", flush=True)
