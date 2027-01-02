# -*- coding: utf-8 -*-
"""v87 Publication Figure 1 and Supplementary Figure S1 (NeuroImage v32).

Generates two standalone, aggregate-only publication figures using ONLY public CSVs
from 04_results/ (zero excluded participant-level intermediates, zero hardcoded paths):
  - FIG1_V32_PIPELINE_AND_EXTERNAL_PREDICTION.{pdf,png}
      A: Conceptual analysis pipeline & two central predictive questions (Q1, Q2)
      B: External out-of-cohort 48-s Q^2 across models
      C: Duration scaling of spectral replacement (G_{P->E}) vs. phase restoration (G_E)
      D: Matched temporal-support controls
  - FIG_S1_V32_GAUSSIAN_APPROXIMATION.{pdf,png}
      A: K=1,000 surrogate expectation |E_theta[C_hat]| vs. deterministic analytic A_E
      B: Boundary/Gaussian approximation gap vs. finite-sample Jensen modulus bias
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
        fig.savefig(os.path.join(d, f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.06)
        fig.savefig(os.path.join(d, f"{stem}.png"), dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png", flush=True)


def make_fig1_v32():
    u45 = pd.read_csv(os.path.join(RES_V13, "V45_UNIFIED_PRIMARY_BOOTSTRAP.csv"))
    v37_sup = pd.read_csv(os.path.join(RES_V13, "V37_TEMPORAL_SUPPORT_CONTROLS.csv"))
    d48 = u45[u45.scope == "dur_48s"].set_index("metric")

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.6))
    plt.subplots_adjust(wspace=0.33, hspace=0.38)

    # Panel A: Publication-style visual pipeline & two evaluation tests (no Q1/Q2 collision)
    ax = axes[0, 0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("A   Analysis pipeline and two predictive tests", loc="left", pad=8)

    def card(x, y, w, h, title_line, body_text, accent, lw=0.95, title_col="#1e293b", title_fs=8.4, body_fs=7.45, stripe_h=0.18):
        rect = patches.Rectangle(
            (x, y), w, h, facecolor="#ffffff", edgecolor="#cbd5e1", linewidth=lw, zorder=2
        )
        ax.add_patch(rect)
        stripe = patches.Rectangle(
            (x, y + h - stripe_h), w, stripe_h, facecolor=accent, edgecolor=accent, linewidth=0.0, zorder=3
        )
        ax.add_patch(stripe)
        cx = x + w / 2.0
        usable_h = h - stripe_h
        if title_line and body_text:
            ax.text(cx, y + usable_h * 0.72, title_line, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=title_col, zorder=4)
            ax.text(cx, y + usable_h * 0.31, body_text, ha="center", va="center",
                    fontsize=body_fs, color="#334155", linespacing=1.34, zorder=4)
        elif title_line:
            ax.text(cx, y + usable_h / 2.0, title_line, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=title_col, zorder=4)

    def arrow(x1, y1, x2, y2, col="#475569", lw=1.15):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.22", color=col, lw=lw),
            zorder=1,
        )

    # Top container: miniature illustrative 4-s EEG epochs (burst vs. flat) on shared scale
    top_frame = patches.Rectangle((0.12, 7.18), 9.76, 2.52, facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.95, zorder=1)
    ax.add_patch(top_frame)
    ax.text(5.00, 9.40,
            "Resting-state 4-s EEG epochs:  Early Split A  $\\rightarrow$  predict held-out Late Split B",
            ha="center", va="center", fontsize=7.65, fontweight="bold", color="#1e293b", zorder=4)

    # Generate two clean illustrative 4-s synthetic traces (shared amplitude scale, fixed seed)
    rng_w = np.random.default_rng(7)
    t_s = np.linspace(0.0, 4.0, 800)
    freqs_w = np.fft.rfftfreq(t_s.size, d=t_s[1] - t_s[0])
    pink_scale = np.where(freqs_w > 0, 1.0 / np.sqrt(np.maximum(freqs_w, 0.5)), 0.0)
    pink_scale[(freqs_w < 1.0) | (freqs_w > 35.0)] = 0.0

    def make_pink():
        ph = rng_w.uniform(0, 2 * np.pi, freqs_w.size)
        x = np.fft.irfft(pink_scale * np.exp(1j * ph), n=t_s.size)
        return x / (np.std(x) + 1e-12)

    burst_env = 0.18 + 0.95 * np.exp(-0.5 * ((t_s - 1.35) / 0.42) ** 2) + 0.85 * np.exp(-0.5 * ((t_s - 2.95) / 0.36) ** 2)
    y_burst = 1.65 * burst_env * np.sin(2 * np.pi * 10.0 * t_s + 0.4) + 0.38 * make_pink()
    y_flat = 0.48 * make_pink() + 0.15 * np.sin(2 * np.pi * 10.0 * t_s + 1.1)
    y_lim = 2.45

    ins_b = ax.inset_axes([0.045, 0.742, 0.435, 0.145])
    ins_b.plot(t_s, y_burst, color="#1f4e79", lw=0.80)
    ins_b.set_xlim(0, 4.0); ins_b.set_ylim(-y_lim, y_lim)
    ins_b.set_xticks([]); ins_b.set_yticks([])
    ins_b.set_facecolor("#ffffff")
    for sp in ins_b.spines.values():
        sp.set_color("#94a3b8"); sp.set_linewidth(0.65)
    ins_b.set_title("High-power alpha burst (4 s)", fontsize=7.0, fontweight="normal", color="#1f4e79", pad=2.5)

    ins_f = ax.inset_axes([0.520, 0.742, 0.435, 0.145])
    ins_f.plot(t_s, y_flat, color="#64748b", lw=0.80)
    ins_f.set_xlim(0, 4.0); ins_f.set_ylim(-y_lim, y_lim)
    ins_f.set_xticks([]); ins_f.set_yticks([])
    ins_f.set_facecolor("#ffffff")
    for sp in ins_f.spines.values():
        sp.set_color("#94a3b8"); sp.set_linewidth(0.65)
    ins_f.set_title("Low-power flat epoch (4 s)", fontsize=7.0, fontweight="normal", color="#475569", pad=2.5)

    # Arrows from EEG container to 3 middle estimator cards
    arrow(1.62, 7.18, 1.62, 6.56, "#475569")
    arrow(5.00, 7.18, 5.00, 6.56, "#475569")
    arrow(8.38, 7.18, 8.38, 6.56, "#475569")

    # Three middle estimator cards (white + thin colored top accent stripe)
    card(0.12, 4.08, 3.00, 2.40,
         "Direct phase ($P$)",
         "Unit phasors\nEqual weight ($1/n$)\nAmplitude discarded",
         "#64748b", title_col="#334155", title_fs=8.4, body_fs=7.45)

    card(3.48, 4.08, 3.04, 2.40,
         "Epoch spectra ($A_N, A_E$)",
         "Unit-area normalized\nEqual weight ($1/n$)\nFourier phases discarded",
         "#1e8449", title_col="#145a32", title_fs=8.35, body_fs=7.45)

    card(6.88, 4.08, 3.00, 2.40,
         "Mean PSD ($A_M$)",
         "Arithmetic-mean PSD\nPower-weighted ($w_e \\propto E_e$)\nHigh-power bursts dominate",
         "#b03a2e", title_col="#7b241c", title_fs=8.4, body_fs=7.35)

    # Strictly vertical, non-crossing arrows into bottom two evaluation cards
    arrow(1.62, 4.08, 1.62, 2.94, "#475569")
    arrow(4.06, 4.08, 4.06, 2.94, "#1e8449")
    arrow(5.94, 4.08, 5.94, 2.94, "#b7950b")
    arrow(8.38, 4.08, 8.38, 2.94, "#b03a2e")

    # Bottom two evaluation cards (Test 1 / Test 2 — avoids Q1/Q2 vs. Q^2 collision)
    card(0.12, 0.30, 4.66, 2.56,
         "Test 1: Spectral replacement ($G_{P\\to E}$)",
         "Can magnitudes alone match direct phase?\nCompare $A_N, A_E$ vs. $P$ predicting held-out $P_B$",
         "#1e8449", title_col="#145a32", title_fs=7.65, body_fs=7.25)

    card(5.22, 0.30, 4.66, 2.56,
         "Test 2: Incremental phase gain ($G_M$ vs. $G_E$)",
         "Does adding $P$ cut error above spectrum?\nCompare $A_M+P$ vs. $A_E+P$  ($\\Delta G = G_M - G_E$)",
         "#b7950b", title_col="#7d6608", title_fs=7.45, body_fs=7.20)

    # Panel B: Out-of-cohort Q^2 at 48 s (former Panel A)
    ax = axes[0, 1]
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
    ax.set_title("B   External $Q^2$ across models at 48 s", loc="left", pad=8)
    ax.set_xlim(0.60, 0.785)
    ax.set_ylim(-1.05, len(models) - 0.45)
    ax.grid(axis="x", alpha=0.22)

    # Panel C: Duration scaling (former Panel B)
    ax = axes[1, 0]
    durs = np.array([4, 8, 16, 32, 48])

    def get_series(m):
        pts, el, eh = [], [], []
        for d in durs:
            r = u45[(u45.scope == f"dur_{d}s") & (u45.metric == m)].iloc[0]
            p = 100.0 * r["point"]
            pts.append(p)
            el.append(p - 100.0 * r["ci_lo"])
            eh.append(100.0 * r["ci_hi"] - p)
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
    ax.set_title("C   Spectral replacement vs. phase restoration", loc="left", pad=8)
    ax.set_ylim(-3.2, 20.5)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.8)

    # Panel D: Matched temporal-support controls (exact former Panel D)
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
            pts.append(p)
            el.append(p - 100.0 * r["ci_lo"])
            eh.append(100.0 * r["ci_hi"] - p)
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

    save_both(fig, "FIG1_V32_PIPELINE_AND_EXTERNAL_PREDICTION")


def make_fig_s1_v32():
    hk = pd.read_csv(os.path.join(RES_V13, "V86_ANONYMIZED_TABLE_S1C_HIGH_K.csv"))
    hk4 = hk[hk.duration_s == 4]
    hk48 = hk[hk.duration_s == 48]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    plt.subplots_adjust(wspace=0.34)

    # Panel A: Former Figure 1C scatter
    ax = axes[0]
    r4 = np.corrcoef(hk4["A_E"], hk4["abs_E_C"])[0, 1]
    r48 = np.corrcoef(hk48["A_E"], hk48["abs_E_C"])[0, 1]
    ax.scatter(hk4["abs_E_C"], hk4["A_E"], s=28, alpha=0.58, color="#85929e", marker="^",
               label=f"4 s ($r = {r4:.3f}$)")
    ax.scatter(hk48["abs_E_C"], hk48["A_E"], s=36, alpha=0.90, color="#1e8449", edgecolors="white", lw=0.45,
               label=f"48 s ($r = {r48:.3f}$)")
    ax.plot([0.24, 0.90], [0.24, 0.90], color="#222", lw=1.0, ls="--", alpha=0.72, label="$y = x$")
    ax.set_xlabel("$K = 1{,}000$ surrogate $|\\mathbb{E}_\\theta[\\hat{C}]|$")
    ax.set_ylabel("Deterministic analytic $A_E$")
    ax.set_title("A   Gaussian approximation to phase marginalization", loc="left", pad=8)
    ax.set_xlim(0.24, 0.92)
    ax.set_ylim(0.24, 0.92)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.8)

    # Panel B: Grouped bar + jittered individual-participant scatter
    ax = axes[1]
    rng = np.random.default_rng(42)
    x_pos = np.array([0.0, 1.0])
    w = 0.32
    ax.axhline(0, color="#333", lw=0.9, ls="--", alpha=0.8)

    series = [
        ("gauss_gap", -w / 2.0, "#2471a3", "Approximation gap ($A_E - |\\mathbb{E}_\\theta[\\hat{C}]|$)"),
        ("mag_bias", +w / 2.0, "#d68910", "Jensen modulus bias ($\\mathbb{E}_\\theta[|\\hat{C}|] - |\\mathbb{E}_\\theta[\\hat{C}]|$)"),
    ]
    for col_name, off, color, label in series:
        vals_list = [hk4[col_name].to_numpy(), hk48[col_name].to_numpy()]
        means = np.array([v.mean() for v in vals_list])
        sds = np.array([v.std(ddof=1) for v in vals_list])
        xs = x_pos + off
        ax.bar(xs, means, width=w * 0.90, color=color, alpha=0.78, edgecolor=color, lw=0.8, label=label, zorder=2)
        ax.errorbar(xs, means, yerr=sds, fmt="none", ecolor="#111111", elinewidth=1.2, capsize=3.2, zorder=4)
        for xi, v, m, sd in zip(xs, vals_list, means, sds):
            jit = rng.uniform(-0.075, 0.075, size=len(v))
            ax.scatter(xi + jit, v, s=11, color=color, alpha=0.35, edgecolors="none", zorder=3)
            if m >= 0:
                yt = max(m + sd, v.max()) + 0.004
                va = "bottom"
                txt = f"+{m:.3f}"
            else:
                yt = min(m - sd, v.min()) - 0.004
                va = "top"
                txt = f"−{abs(m):.3f}"
            ax.text(xi, yt, txt, ha="center", va=va, fontsize=8.0, fontweight="bold", color=color)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["4 s (1 epoch)", "48 s (12 epochs)"], fontsize=8.6)
    ax.set_ylabel("Difference (phase persistence units)")
    ax.set_title("B   Approximation gap vs. Jensen modulus bias", loc="left", pad=8)
    ax.set_ylim(-0.134, 0.118)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.0)

    save_both(fig, "FIG_S1_V32_GAUSSIAN_APPROXIMATION")


if __name__ == "__main__":
    make_fig1_v32()
    make_fig_s1_v32()
    print("v87 FIGURE 1 AND FIGURE S1 GENERATED.", flush=True)
