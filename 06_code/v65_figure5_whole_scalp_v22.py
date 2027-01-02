# -*- coding: utf-8 -*-
"""v65 Publication Figure 5 (6-panel Whole-Scalp, Frequency-Resolved Generalization, 5-30 Hz x 24 channels).

Panels:
  A: Channel (24, anterior -> posterior) x Frequency (5-30 Hz) heatmap of G_M (%)
  B: Channel x Frequency heatmap of G_E (%)
  C: Channel x Frequency heatmap of Delta_G = G_M - G_E (pp)
  D: 2D scalp topographies of Delta_G at 6 Hz (theta), 10 Hz (alpha), and 20 Hz (beta)
  E: Frequency-resolved channel distribution (median & IQR of Delta_G vs. G_E, plus Q^2(A_E))
  F: Cross-cohort directional reproducibility (TDBRAIN->Dortmund vs. Dortmund->TDBRAIN across all 624 cells)
"""
import os
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle, Polygon, Arc

V13_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ_ROOT = os.path.dirname(V13_ROOT)
RES_V13 = os.path.join(V13_ROOT, "04_results")
_RES_PROJ_CAND = os.path.join(PROJ_ROOT, "results")
RES_PROJ = _RES_PROJ_CAND if os.path.isdir(_RES_PROJ_CAND) else os.path.join(V13_ROOT, "figures")
os.makedirs(RES_PROJ, exist_ok=True)

# Ordered Anterior -> Posterior for crisp topographic heatmaps
CH_ORDER = [
    "Fp1", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "FC3", "FC4",
    "T7", "C3", "Cz", "C4", "T8",
    "CP3", "CP4",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "Oz", "O2",
]

# Standard 10-20 2D azimuthal equidistant scalp coordinates (unit head radius = 1.0)
CH_XY = {
    "Fp1": (-0.309,  0.951), "Fp2": ( 0.309,  0.951),
    "F7":  (-0.809,  0.588), "F3":  (-0.390,  0.560), "Fz":  ( 0.000,  0.530),
    "F4":  ( 0.390,  0.560), "F8":  ( 0.809,  0.588),
    "FC3": (-0.430,  0.275), "FC4": ( 0.430,  0.275),
    "T7":  (-0.980,  0.000), "C3":  (-0.500,  0.000), "Cz":  ( 0.000,  0.000),
    "C4":  ( 0.500,  0.000), "T8":  ( 0.980,  0.000),
    "CP3": (-0.430, -0.275), "CP4": ( 0.430, -0.275),
    "P7":  (-0.809, -0.588), "P3":  (-0.390, -0.560), "Pz":  ( 0.000, -0.530),
    "P4":  ( 0.390, -0.560), "P8":  ( 0.809, -0.588),
    "O1":  (-0.309, -0.951), "Oz":  ( 0.000, -0.985), "O2":  ( 0.309, -0.951),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_topomap(ax, vals_dict, vmin, vmax, cmap, title):
    pts = np.array([CH_XY[c] for c in CH_ORDER])
    vals = np.array([vals_dict[c] for c in CH_ORDER])
    gx = np.linspace(-1.05, 1.05, 160)
    gy = np.linspace(-1.05, 1.05, 160)
    GX, GY = np.meshgrid(gx, gy)
    mask = (GX**2 + GY**2) <= 1.01**2
    rbf = RBFInterpolator(pts, vals, kernel="thin_plate_spline", smoothing=0.02)
    grid = np.full_like(GX, np.nan)
    grid[mask] = rbf(np.column_stack([GX[mask], GY[mask]]))

    im = ax.imshow(
        grid, origin="lower", extent=[-1.05, 1.05, -1.05, 1.05],
        cmap=cmap, vmin=vmin, vmax=vmax, interpolation="bilinear"
    )
    # Subtle contour lines
    ax.contour(GX, GY, grid, levels=5, colors="#222222", linewidths=0.4, alpha=0.45)

    # Head outline, nose, and ears
    head = Circle((0, 0), 1.01, fill=False, edgecolor="#1a1a1a", linewidth=1.35, zorder=5)
    ax.add_patch(head)
    nose = Polygon([(-0.11, 1.00), (0.0, 1.15), (0.11, 1.00)], closed=False,
                   fill=False, edgecolor="#1a1a1a", linewidth=1.35, zorder=5)
    ax.add_patch(nose)
    ear_l = Arc((-1.02, 0.0), 0.16, 0.34, angle=0, theta1=90, theta2=270, color="#1a1a1a", linewidth=1.1, zorder=5)
    ear_r = Arc(( 1.02, 0.0), 0.16, 0.34, angle=0, theta1=-90, theta2=90, color="#1a1a1a", linewidth=1.1, zorder=5)
    ax.add_patch(ear_l)
    ax.add_patch(ear_r)

    ax.scatter(pts[:, 0], pts[:, 1], s=11, c="#111111", edgecolors="white", linewidths=0.45, zorder=6)
    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.12, 1.22)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8.4, fontweight="bold", pad=2)
    return im


def main():
    df = pd.read_csv(os.path.join(RES_V13, "V63_WHOLE_SCALP_FREQ_SUMMARY.csv"))
    df_f = pd.read_csv(os.path.join(RES_V13, "V63_WHOLE_SCALP_BY_FREQ.csv"))
    freqs = sorted(df["freq_hz"].unique())

    piv_GM = df.pivot(index="channel", columns="freq_hz", values="G_M").loc[CH_ORDER, freqs].to_numpy()
    piv_GE = df.pivot(index="channel", columns="freq_hz", values="G_E").loc[CH_ORDER, freqs].to_numpy()
    piv_dG = df.pivot(index="channel", columns="freq_hz", values="Delta_G").loc[CH_ORDER, freqs].to_numpy()

    vmax_hm = float(np.ceil(max(np.percentile(piv_GM, 99), np.percentile(piv_dG, 99), 10.0)))
    vmin_hm = -max(3.0, float(np.ceil(abs(min(piv_GE.min(), piv_dG.min(), -2.0)))))
    # Symmetric diverging colormap centered cleanly at 0 for immediate visual comparison
    vlim = max(vmax_hm, 12.0)

    fig = plt.figure(figsize=(13.2, 8.2), dpi=300)
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.12, 1.0], width_ratios=[1.0, 1.0, 1.05],
                           hspace=0.33, wspace=0.28, left=0.055, right=0.965, top=0.93, bottom=0.075)

    # Panels A, B, C: Channel x Frequency heatmaps
    xt_vals = [5, 10, 15, 20, 25, 30]
    xt_pos = [freqs.index(v) for v in xt_vals]

    panels = [
        (0, 0, piv_GM, "A   Mean-PSD phase gain $G_M$ (%)", "RdBu_r", -vlim, vlim, "%"),
        (0, 1, piv_GE, "B   Epoch-wise residual gain $G_E$ (%)", "RdBu_r", -vlim, vlim, "%"),
        (0, 2, piv_dG, "C   Aggregation reduction $\\Delta G = G_M - G_E$ (pp)", "RdBu_r", -vlim, vlim, "pp"),
    ]
    for r, c, mat, title, cmap_name, vmin, vmax, unit in panels:
        ax = fig.add_subplot(gs[r, c])
        im = ax.imshow(mat, aspect="auto", origin="upper", cmap=cmap_name, vmin=vmin, vmax=vmax)
        ax.set_xticks(xt_pos)
        ax.set_xticklabels([str(v) for v in xt_vals])
        ax.set_xlabel("Center frequency (Hz)")
        ax.set_yticks(np.arange(len(CH_ORDER)))
        ax.set_yticklabels(CH_ORDER if c == 0 else [])
        if c == 0:
            ax.set_ylabel("EEG channel (anterior $\\rightarrow$ posterior)")
        ax.set_title(title, loc="left", fontweight="bold", pad=6)
        # Subtle alpha-band guide lines (8-12 Hz)
        ax.axvline(freqs.index(8) - 0.5, color="#333333", lw=0.6, ls="--", alpha=0.55)
        ax.axvline(freqs.index(12) + 0.5, color="#333333", lw=0.6, ls="--", alpha=0.55)
        # Subtle occipital guide line (above O1)
        ax.axhline(20.5, color="#333333", lw=0.55, ls=":", alpha=0.55)
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
        cb.ax.tick_params(labelsize=7.0)
        cb.set_label(unit, fontsize=7.5)

    # Panel D: 3 Scalp topographies at 6, 10, 20 Hz
    gs_topo = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, 0], wspace=0.06)
    topo_freqs = [6, 10, 20]
    topo_max = max(float(df[df.freq_hz.isin(topo_freqs)]["Delta_G"].max()), 6.0)
    topo_lim = float(np.ceil(topo_max))
    for i, tf in enumerate(topo_freqs):
        ax_t = fig.add_subplot(gs_topo[0, i])
        sub_t = df[df.freq_hz == tf].set_index("channel")["Delta_G"].to_dict()
        im_t = plot_topomap(ax_t, sub_t, -topo_lim, topo_lim, "RdBu_r", f"{tf} Hz")
    # Align Panel D title cleanly at the exact height of Panels E and F
    pos_d = gs[1, 0].get_position(fig)
    fig.text(pos_d.x0, pos_d.y1 + 0.014, "D   $\\Delta G$ scalp topography", fontsize=9.2, fontweight="bold",
             ha="left", va="bottom")
    # Shared horizontal colorbar neatly beneath the 3 head maps
    cax_d = fig.add_axes([pos_d.x0 + 0.025, pos_d.y0 + 0.032, pos_d.width - 0.05, 0.016])
    cb_d = fig.colorbar(im_t, cax=cax_d, orientation="horizontal")
    cb_d.ax.tick_params(labelsize=7.0)
    cb_d.set_label("$\\Delta G = G_M - G_E$ (pp)", fontsize=7.6)

    # Panel E: Frequency-resolved distribution across 24 channels + Q^2(A_E) reliability
    ax_e = fig.add_subplot(gs[1, 1])
    f_arr = df_f["freq_hz"].to_numpy()
    med_dG = df_f["median_Delta_G"].to_numpy()
    q25_dG = df_f["q25_Delta_G"].to_numpy()
    q75_dG = df_f["q75_Delta_G"].to_numpy()
    # Also compute median & IQR of G_E per frequency
    ge_med = df.groupby("freq_hz")["G_E"].median().loc[f_arr].to_numpy()
    ge_q25 = df.groupby("freq_hz")["G_E"].quantile(0.25).loc[f_arr].to_numpy()
    ge_q75 = df.groupby("freq_hz")["G_E"].quantile(0.75).loc[f_arr].to_numpy()

    ax_e.axvspan(8, 12, color="#f2f4f7", zorder=0)
    ax_e.axhline(0, color="#666666", lw=0.8, ls="--", zorder=1)
    ax_e.fill_between(f_arr, q25_dG, q75_dG, color="#b2182b", alpha=0.22, label="$\\Delta G$ IQR (24 ch)")
    ax_e.plot(f_arr, med_dG, color="#b2182b", lw=2.0, marker="o", ms=3.2, label="$\\Delta G$ median (pp, left)")
    ax_e.fill_between(f_arr, ge_q25, ge_q75, color="#2166ac", alpha=0.18)
    ax_e.plot(f_arr, ge_med, color="#2166ac", lw=1.7, ls="-", marker="s", ms=2.6, label="$G_E$ median / IQR (%, left)")
    ax_e.set_xlabel("Center frequency (Hz)")
    ax_e.set_ylabel("$\\Delta G$ (pp, red) / $G_E$ (%, blue)", color="#1a1a1a", fontweight="bold")
    ax_e.spines["left"].set_linewidth(1.15)
    ax_e.set_xlim(4.5, 30.5)
    ax_e.set_title("E   Channel distribution & reliability", loc="left", fontweight="bold", pad=6)

    ax_e2 = ax_e.twinx()
    ax_e2.spines["top"].set_visible(False)
    ax_e2.spines["right"].set_visible(True)
    ax_e2.spines["right"].set_color("#1b5e20")
    ax_e2.spines["right"].set_linewidth(1.25)
    ax_e2.plot(f_arr, df_f["mean_Q2_E"].to_numpy(), color="#1b5e20", lw=1.6, ls="--", label="Mean $Q^2(A_E)$ (right)")
    ax_e2.set_ylabel("Mean external $Q^2(A_E)$ (right axis)", color="#1b5e20", fontweight="bold")
    ax_e2.tick_params(axis="y", colors="#1b5e20", labelsize=7.3)
    ax_e2.set_ylim(0.0, max(0.85, float(df_f["mean_Q2_E"].max()) + 0.1))

    h1, l1 = ax_e.get_legend_handles_labels()
    h2, l2 = ax_e2.get_legend_handles_labels()
    ax_e.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.90)

    # Panel F: Cross-cohort directional reproducibility (TD->DO vs DO->TD across all 624 cells)
    ax_f = fig.add_subplot(gs[1, 2])
    x_td = df["Delta_G_TD2DO"].to_numpy()
    y_do = df["Delta_G_DO2TD"].to_numpy()
    band_colors = []
    for f0 in df["freq_hz"]:
        if f0 <= 7:
            band_colors.append("#7570b3")   # Theta
        elif f0 <= 12:
            band_colors.append("#d95f02")   # Alpha
        elif f0 <= 20:
            band_colors.append("#1b9e77")   # Low beta
        else:
            band_colors.append("#666666")   # High beta
    for bname, flo, fhi, col in [
        ("Theta (5–7 Hz)", 5, 7, "#7570b3"),
        ("Alpha (8–12 Hz)", 8, 12, "#d95f02"),
        ("Low beta (13–20 Hz)", 13, 20, "#1b9e77"),
        ("High beta (21–30 Hz)", 21, 30, "#666666"),
    ]:
        m = (df["freq_hz"] >= flo) & (df["freq_hz"] <= fhi)
        ax_f.scatter(x_td[m], y_do[m], s=14, alpha=0.72, color=col, edgecolors="none", label=bname)
    lo_lim = min(float(x_td.min()), float(y_do.min()), -2.0) - 0.8
    hi_lim = max(float(x_td.max()), float(y_do.max()), 10.0) + 1.0
    ax_f.plot([lo_lim, hi_lim], [lo_lim, hi_lim], color="#222222", lw=0.9, ls="--")
    ax_f.axhline(0, color="#999999", lw=0.6, ls=":")
    ax_f.axvline(0, color="#999999", lw=0.6, ls=":")
    r_dir = float(np.corrcoef(x_td, y_do)[0, 1])
    frac_pos = 100.0 * float((df["Delta_G"] > 0).mean())
    ax_f.text(0.04, 0.94, f"624 channel–freq cells\n$r = {r_dir:.3f}$\n$\\Delta G > 0$: {frac_pos:.1f}%",
              transform=ax_f.transAxes, ha="left", va="top", fontsize=7.6,
              bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax_f.set_xlim(lo_lim, hi_lim)
    ax_f.set_ylim(lo_lim, hi_lim)
    ax_f.set_xlabel("$\\Delta G$ TDBRAIN $\\rightarrow$ Dortmund (pp)")
    ax_f.set_ylabel("$\\Delta G$ Dortmund $\\rightarrow$ TDBRAIN (pp)")
    ax_f.set_title("F   Cross-cohort directional reproducibility", loc="left", fontweight="bold", pad=6)
    ax_f.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", framealpha=0.9)

    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        fig.savefig(os.path.join(out_d, "FIG5_V22_WHOLE_SCALP_GENERALIZATION.png"), dpi=300, bbox_inches="tight", pad_inches=0.08)
        fig.savefig(os.path.join(out_d, "FIG5_V22_WHOLE_SCALP_GENERALIZATION.pdf"), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("Saved FIG5_V22_WHOLE_SCALP_GENERALIZATION.{png,pdf}", flush=True)


if __name__ == "__main__":
    main()
