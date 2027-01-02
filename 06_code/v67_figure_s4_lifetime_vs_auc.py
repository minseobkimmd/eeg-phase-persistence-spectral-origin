# -*- coding: utf-8 -*-
"""v67 Supplementary Figure S4: Lag-Resolved Mechanism of Lifetime vs. AUC Operator Sensitivity.

Panel A: Mean lag profiles (0.5-16.0 cycles) of observed P_A, mean-PSD A_M, and epoch-wise A_E
         with relative inflation (A_M - A_E)/A_E staying +13.3% to +14.4% across 5-16 cycles,
         while observed P_A hits its finite-sample noise floor (~0.15) above 11 cycles.
Panel B: Operator-dependent cancellation across 0.5-8, 0.5-12, and 0.5-16 cycles comparing
         mean relative AUC shift (+6.7% to +8.4%) vs. median relative 90%-CDF lifetime shift
         (+1.0% to +1.6%) alongside the 70.6%-73.3% numerator cancellation rate.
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
    "font.size": 8.4,
    "axes.titlesize": 9.6,
    "axes.labelsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main():
    prof = pd.read_csv(os.path.join(RES_V13, "V64_LAG_PROFILE_CURVES.csv"))
    mech = pd.read_csv(os.path.join(RES_V13, "V64_LIFETIME_VS_AUC_MECHANISM.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)
    plt.subplots_adjust(left=0.07, right=0.93, top=0.88, bottom=0.15, wspace=0.34)

    # Panel A: Lag curves + relative inflation on twin axis
    lags = prof["lag_cycles"].to_numpy()
    ax1.plot(lags, prof["mean_PA"], color="#111111", lw=2.0, label="Observed phase $P_A(k)$")
    ax1.plot(lags, prof["mean_AM"], color="#d95f02", lw=1.9, ls="--", label="Mean-PSD $A_M(k)$")
    ax1.plot(lags, prof["mean_AE"], color="#1f78b4", lw=1.9, label="Epoch-wise $A_E(k)$")
    ax1.axvspan(11.5, 16.0, color="#f4f4f4", zorder=0)
    ax1.text(13.75, 0.22, "Observed\nnoise floor\n(~0.15)", ha="center", va="bottom", fontsize=7.4, color="#555555")
    ax1.set_xlabel("Lag (cycles at 10 Hz)")
    ax1.set_ylabel("Mean phase persistence $C_1(k)$")
    ax1.set_xlim(0.5, 16.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_title("A   Lag-resolved curves & sustained relative inflation", loc="left", fontweight="bold", pad=7)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["right"].set_visible(True)
    ax1r.spines["right"].set_color("#b2182b")
    ax1r.plot(lags, prof["rel_diff_pct"], color="#b2182b", lw=1.7, ls=":", label="Rel. inflation $(A_M-A_E)/A_E$ (%)")
    ax1r.set_ylabel("Relative inflation $(A_M - A_E)/A_E$ (%)", color="#b2182b")
    ax1r.tick_params(axis="y", colors="#b2182b")
    ax1r.set_ylim(0, 22.5)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: AUC vs 90%-CDF Lifetime shift & numerator cancellation
    x = np.arange(len(mech))
    w = 0.34
    b1 = ax2.bar(x - w / 2, mech["mean_rel_auc_shift_pct"], w, color="#d95f02", label="Mean rel. AUC shift (%)")
    b2 = ax2.bar(x + w / 2, mech["median_rel_L_shift_pct"], w, color="#1f78b4", label="Median rel. 90%-CDF lifetime shift (%)")
    for rect in b1:
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.22,
                 f"+{rect.get_height():.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#b04a00")
    for rect in b2:
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.22,
                 f"+{rect.get_height():.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#155787")

    # Annotate cancellation rate & first-order correlation above each group
    for i, row in mech.iterrows():
        ax2.text(i, 9.4,
                 f"Cancel: {row['median_numer_cancel_pct']:.1f}%\n($r = {row['first_order_r']:.2f}$)",
                 ha="center", va="bottom", fontsize=7.3, color="#333333",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#f7f9fb", edgecolor="#cfd8e3"))

    ax2.set_xticks(x)
    ax2.set_xticklabels(mech["lag_range"].tolist())
    ax2.set_xlabel("Integration lag range")
    ax2.set_ylabel("Relative estimator shift, $A_M$ vs. $A_E$ (%)")
    ax2.set_ylim(0, 14.8)
    ax2.set_title("B   Quantile-numerator cancellation in 90%-CDF lifetime", loc="left", fontweight="bold", pad=7)
    ax2.legend(loc="upper center", ncol=1, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    for out_d in dict.fromkeys([RES_V13, RES_PROJ]):
        fig.savefig(os.path.join(out_d, "FIG_S4_V22_LIFETIME_VS_AUC.png"), dpi=300)
        fig.savefig(os.path.join(out_d, "FIG_S4_V22_LIFETIME_VS_AUC.pdf"))
    plt.close(fig)
    print("Saved FIG_S4_V22_LIFETIME_VS_AUC.{png,pdf}", flush=True)


if __name__ == "__main__":
    main()
