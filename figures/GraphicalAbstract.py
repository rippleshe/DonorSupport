"""Elsevier Computational Biology and Chemistry (CBC) Graphical Abstract for DonorSupport.

Exact Elsevier 5:2 wide-aspect specification (10.0 x 4.0 in -> 3000 x 1200 px at 300 dpi,
exceeding the 1328 x 531 px minimum):
  - ZERO internal "Graphical Abstract" heading (per Elsevier Guide for Authors).
  - Pure real-data 3-panel visual narrative (ZERO clip-art, ZERO AI-PPT boxes):
      Left   : The Single-Donor Scaling Paradox (Baron beta 2D PCA contour contraction:
               6x more cells from D=1 shrinks q_90 and quadruples FPR; 26/26 separate donors worsen).
      Center : Query-Time Local Donor Support D_eff(x) (Baron pancreas UMAP exposing 65.2% < 2
               and 96.9% acinar monopoly masked by 96.3% k-NN accuracy).
      Right  : Nested LODO + 4-Quadrant Resolution (real Baron human4 decision plane:
               Q1/Q2/Q3/Q4; 34-donor marginal median FPR 7.0%, 67.5% total recall).
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIG_DIR))

from _cbc_style import (
    CMAP_DEFF,
    INK,
    OI_BLUE,
    OI_TEAL,
    OI_VERMILION,
    QUIET_GRAY,
    RESULTS_DIR,
    apply_cbc_style,
    style_colorbar,
    style_open_axes,
    style_umap_frameless,
    sync_manuscript_copy,
)


def main() -> None:
    apply_cbc_style()

    npz = np.load(RESULTS_DIR / "viz_baron_beta_contours.npz")
    df_b = pd.read_csv(RESULTS_DIR / "viz_baron_monopoly_umap.csv")
    df_plane = pd.read_csv(RESULTS_DIR / "viz_two_axis_decision_plane.csv")

    # Strict 5:2 aspect ratio (10.0 x 4.0 in => 3000 x 1200 px at 300 dpi)
    fig = plt.figure(figsize=(10.0, 4.0))
    outer = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.00, 1.12, 1.06],
        wspace=0.36,
        left=0.060, right=0.985, top=0.835, bottom=0.175,
    )

    # ==================================================================
    # Panel 1 (Left): Single-Donor Manifold Contraction Paradox (Real Data)
    # ==================================================================
    ax1 = fig.add_subplot(outer[0, 0])
    for sp in ax1.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.85)
    ax1.tick_params(direction="in", length=2.5, width=0.70, labelsize=7.6, color=INK, labelcolor=INK)

    gx, gy = npz["gx"], npz["gy"]
    XX, YY = np.meshgrid(gx, gy)
    Z_d1_large = npz["Z_d1_large"]
    Z_te = npz["Z_te"]
    q_s, q_l = float(npz["q90_d1_small"]), float(npz["q90_d1_large"])
    fpr_s, fpr_l = float(npz["fpr_d1_small"]), float(npz["fpr_d1_large"])
    fl_l = npz["flags_d1_large"].astype(bool)

    ax1.scatter(Z_d1_large[:, 0], Z_d1_large[:, 1], s=7, c=QUIET_GRAY, alpha=0.80, linewidths=0, rasterized=True, zorder=1)
    ax1.contour(XX, YY, npz["field_d1_small"], levels=[q_s], colors=[INK], linestyles=["--"], linewidths=[1.15], zorder=3)
    ax1.contour(XX, YY, npz["field_d1_large"], levels=[q_l], colors=[OI_VERMILION], linestyles=["-"], linewidths=[1.65], zorder=4)
    ax1.scatter(Z_te[~fl_l, 0], Z_te[~fl_l, 1], s=11, facecolors="none", edgecolors=OI_BLUE, linewidths=0.65, alpha=0.80, zorder=5)
    ax1.scatter(Z_te[fl_l, 0], Z_te[fl_l, 1], s=17, marker="^", c=OI_VERMILION, edgecolors=INK, linewidths=0.35, alpha=0.95, zorder=6)

    ax1.set_xlim(float(gx.min()) + 0.5, float(gx.max()) - 0.5)
    ax1.set_ylim(float(gy.min()) - 1.4, float(gy.max()) + 1.0)
    ax1.set_xlabel("Beta-cell PC 1 (2D PCA)", fontsize=8.4)
    ax1.set_ylabel("Beta-cell PC 2", fontsize=8.4)
    ax1.set_title("1. More single-donor cells inflate FPR", fontsize=9.2, fontweight="bold", pad=9.0)

    ax1.text(
        0.04, 0.95,
        f"$D=1$: $6\\times$ cells shrink $q_{{90}}$\nFPR: {fpr_s:.1f}% $\\rightarrow$ {fpr_l:.1f}% (26/26 sep. worsen)",
        transform=ax1.transAxes, ha="left", va="top", fontsize=7.0, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor="#9AA3AF", linewidth=0.60, alpha=0.94),
        zorder=8,
    )
    h_q1 = plt.Line2D([], [], color=INK, ls="--", lw=1.15, label="$q_{90}$ ($N=100$)")
    h_q6 = plt.Line2D([], [], color=OI_VERMILION, ls="-", lw=1.65, label="$q_{90}$ ($N=600$)")
    h_fp = plt.Line2D([], [], color="none", marker="^", ms=4.8, markerfacecolor=OI_VERMILION, markeredgecolor=INK, markeredgewidth=0.4, label="False novel")
    ax1.legend(handles=[h_q1, h_q6, h_fp], loc="lower left", fontsize=6.6, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, handlelength=1.2, borderaxespad=0.2)

    # ==================================================================
    # Panel 2 (Center): Local Effective Donor Support D_eff(x) Audit
    # ==================================================================
    gs_mid = outer[0, 1].subgridspec(1, 2, width_ratios=[1.0, 0.058], wspace=0.04)
    ax2 = fig.add_subplot(gs_mid[0, 0])
    bx, by = df_b["umap1"].to_numpy(), df_b["umap2"].to_numpy()
    b_de = df_b["d_eff_pca"].to_numpy()
    b_ct = df_b["cell_type"].to_numpy()
    norm_b = TwoSlopeNorm(vmin=1.0, vcenter=2.0, vmax=3.0)
    ord_de = np.argsort(-b_de)
    sc2 = ax2.scatter(
        bx[ord_de], by[ord_de], s=2.8, c=b_de[ord_de], cmap=CMAP_DEFF, norm=norm_b,
        alpha=0.90, linewidths=0, rasterized=True,
    )
    style_umap_frameless(ax2, bx, by, show_axes_L=True)

    # Label acinar monopoly niche directly on real coordinates
    m_ac = b_ct == "acinar"
    cx_ac, cy_ac = float(np.median(bx[m_ac])), float(np.median(by[m_ac]))
    ax2.annotate(
        "Acinar monopoly\n(96.9% $D_{\\mathrm{eff}} < 2$)",
        xy=(cx_ac, cy_ac), xytext=(cx_ac - 5.5, cy_ac + 4.8),
        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor=OI_VERMILION, linewidth=0.70, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.85, shrinkA=1, shrinkB=4),
        zorder=7,
    )
    ax2.text(
        0.50, -0.05,
        "65.2% Baron & 17.8% HCA heart $< 2$\nmasked by 96%–99% $k$-NN accuracy",
        transform=ax2.transAxes, ha="center", va="top", fontsize=7.1, color=INK,
    )
    ax2.set_title("2. Audit local donor support $D_{\\mathrm{eff}}(x)$", fontsize=9.2, fontweight="bold", pad=9.0)

    cax2 = fig.add_subplot(gs_mid[0, 1])
    cb2 = fig.colorbar(sc2, cax=cax2)
    style_colorbar(cb2, "$D_{\\mathrm{eff}}(x)$", ticks=[1.0, 2.0, 3.0], labelpad=2.5)

    # ==================================================================
    # Panel 3 (Right): Nested LODO + Symmetric 4-Quadrant Resolution
    # ==================================================================
    ax3 = fig.add_subplot(outer[0, 2])
    style_open_axes(ax3, grid_axis=None)

    sub_p = df_plane[
        (df_plane["cohort"] == "Baron_Pancreas")
        & (df_plane["embedding"] == "Unintegrated_PCA")
        & (df_plane["test_donor"] == "human4")
    ]
    q_cell = float(sub_p["q_cell"].iloc[0])
    q_lodo = float(sub_p["q_lodo"].iloc[0])
    known = sub_p[sub_p["is_novel"] == 0]
    novel = sub_p[sub_p["is_novel"] == 1]
    fpr_l = float(np.mean(known["anomaly_score"] > q_lodo) * 100.0)
    rec_q2 = float(np.mean(novel["decision"] == "supported-candidate-anomaly") * 100.0)
    rec_q4 = float(np.mean(novel["decision"] == "low-support-candidate-anomaly") * 100.0)

    x_split = (2.0 - 0.95) / (3.05 - 0.95)
    ax3.axhspan(7.0, q_lodo, xmin=0.0, xmax=x_split, color="#F3EFEA", alpha=0.72, zorder=0)
    ax3.axhspan(q_lodo, 25.8, xmin=0.0, xmax=x_split, color="#FBF0D9", alpha=0.70, zorder=0)
    ax3.axhspan(q_lodo, 25.8, xmin=x_split, xmax=1.0, color="#E4F4EE", alpha=0.60, zorder=0)

    ax3.scatter(known["d_eff"], known["anomaly_score"], s=10, c="#8BA7C2", alpha=0.48, linewidths=0, rasterized=True, label="Held-out known", zorder=2)
    ax3.scatter(novel["d_eff"], novel["anomaly_score"], s=17, marker="^", c=OI_TEAL, edgecolors=INK, linewidths=0.30, alpha=0.86, rasterized=True, label="Unseen ductal", zorder=3)

    ax3.axvline(2.0, color=INK, ls="--", lw=1.05, zorder=4)
    ax3.axhline(q_cell, color=OI_VERMILION, ls=":", lw=1.25, zorder=4)
    ax3.axhline(q_lodo, color=OI_BLUE, ls="-", lw=1.55, zorder=4)

    wb = dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92)
    ax3.text(1.47, 25.3, f"Q4: Review\n({rec_q4:.1f}% rec.)", ha="center", va="top", fontsize=6.7, fontweight="bold", color=INK)
    ax3.text(2.53, 25.3, f"Q2: Candidate anomaly\n({rec_q2:.1f}% rec.)", ha="center", va="top", fontsize=6.5, fontweight="bold", color=INK)
    ax3.text(1.47, 7.3, "Q3: Abstain", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK, bbox=wb, zorder=6)
    ax3.text(2.53, 7.3, "Q1: Putative known", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=INK, bbox=wb, zorder=6)
    # Place LODO box cleanly in empty left Q4 whitespace
    ax3.annotate(
        f"Nested LODO ({fpr_l:.1f}%)\n34-donor med. 7.0%",
        xy=(1.22, q_lodo), xytext=(1.01, 17.5),
        ha="left", va="center", fontsize=6.1, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor=OI_BLUE, linewidth=0.70, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>", color=OI_BLUE, lw=0.90, shrinkA=0, shrinkB=2),
        zorder=7,
    )
    ax3.text(3.01, q_cell - 0.35, "Cell LOO", ha="right", va="top", fontsize=6.1, color=INK, bbox=wb, zorder=5)

    ax3.set_xlim(0.95, 3.05)
    ax3.set_ylim(7.0, 25.8)
    ax3.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax3.set_xlabel("Local effective donor support $D_{\\mathrm{eff}}(x)$", fontsize=8.4)
    ax3.set_ylabel("30D $k$-NN anomaly score $s(x)$", fontsize=8.4)
    ax3.set_title("3. Nested LODO & 4-quadrant rule", fontsize=9.2, fontweight="bold", pad=9.0)
    leg3 = ax3.legend(loc="upper left", bbox_to_anchor=(0.01, 0.80), fontsize=6.0, frameon=True, facecolor="white", edgecolor="#B8C0CC", framealpha=0.95, handletextpad=0.18)
    leg3.get_frame().set_linewidth(0.50)

    # Subtle flow arrows centered cleanly between stages across top header
    for x_arr in (0.352, 0.692):
        fig.text(x_arr, 0.905, "$\\longrightarrow$", ha="center", va="center", fontsize=14.0, fontweight="bold", color=INK)

    out_pdf = FIG_DIR / "GraphicalAbstract.pdf"
    sync_manuscript_copy(fig, out_pdf, "GraphicalAbstract")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


if __name__ == "__main__":
    main()
