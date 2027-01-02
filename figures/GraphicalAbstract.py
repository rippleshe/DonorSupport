"""Elsevier Computational Biology and Chemistry (CBC) Graphical Abstract for DonorSupport.

Exact Elsevier 5:2 wide-aspect specification (10.0 x 4.0 in -> 3000 x 1200 px at 300 dpi):
  - ZERO internal "Graphical Abstract" heading (per Elsevier Guide for Authors).
  - Pure real-data 3-panel visual narrative synced to the unified low-saturation terracotta /
    deep steel-blue / muted teal semantic palette and pure-black Arial typography (>= 8.5 pt):
      1. More single-donor cells inflate FPR (Baron beta 2D PCA contour contraction).
      2. Audit local donor support D_eff(x) (Baron pancreas UMAP, 65.2% < 2).
      3. Nested LODO & 4-quadrant triage (Baron human4 decision plane, Q1-Q4).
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
    C_FAIL,
    C_NOVEL,
    C_PASS,
    INK,
    QUIET_GRAY,
    RESULTS_DIR,
    apply_cbc_style,
    style_colorbar,
    style_open_axes,
    style_umap_frameless,
    sync_manuscript_copy,
)

GA_TITLE = 10.0
GA_LABEL = 9.0
GA_TICK = 8.5


def main() -> None:
    apply_cbc_style()

    npz = np.load(RESULTS_DIR / "viz_baron_beta_contours.npz")
    df_b = pd.read_csv(RESULTS_DIR / "viz_baron_monopoly_umap.csv")
    df_plane = pd.read_csv(RESULTS_DIR / "viz_two_axis_decision_plane.csv")

    # Exact 5:2 Elsevier Graphical Abstract canvas (3000 x 1200 px at 300 dpi)
    fig = plt.figure(figsize=(10.0, 4.0))
    outer = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.02, 1.08, 1.05],
        wspace=0.32,
        left=0.062, right=0.980, top=0.745, bottom=0.145,
    )

    # ==================================================================
    # Panel 1 (Left): Single-Donor Manifold Contraction Paradox
    # ==================================================================
    ax1 = fig.add_subplot(outer[0, 0])
    for sp in ax1.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.75)
    ax1.tick_params(direction="in", length=2.8, width=0.70, labelsize=GA_TICK, color=INK, labelcolor=INK)

    gx, gy = npz["gx"], npz["gy"]
    XX, YY = np.meshgrid(gx, gy)
    Z_d1_large = npz["Z_d1_large"]
    Z_te = npz["Z_te"]
    q_s, q_l = float(npz["q90_d1_small"]), float(npz["q90_d1_large"])
    fpr_s, fpr_l = float(npz["fpr_d1_small"]), float(npz["fpr_d1_large"])
    fl_l = npz["flags_d1_large"].astype(bool)

    ax1.scatter(Z_d1_large[:, 0], Z_d1_large[:, 1], s=7, c=QUIET_GRAY, alpha=0.80, linewidths=0, rasterized=True, zorder=1)
    ax1.contour(XX, YY, npz["field_d1_small"], levels=[q_s], colors=[INK], linestyles=["--"], linewidths=[1.15], zorder=3)
    ax1.contour(XX, YY, npz["field_d1_large"], levels=[q_l], colors=[C_FAIL], linestyles=["-"], linewidths=[1.65], zorder=4)
    ax1.scatter(Z_te[~fl_l, 0], Z_te[~fl_l, 1], s=11, facecolors="none", edgecolors=C_PASS, linewidths=0.65, alpha=0.80, zorder=5)
    ax1.scatter(Z_te[fl_l, 0], Z_te[fl_l, 1], s=17, marker="^", c=C_FAIL, edgecolors=INK, linewidths=0.35, alpha=0.95, zorder=6)

    ax1.set_xlim(float(gx.min()) + 0.5, float(gx.max()) - 0.5)
    ax1.set_ylim(float(gy.min()) - 1.4, float(gy.max()) + 1.0)
    ax1.set_xlabel("Beta-cell PC 1 (2D PCA)", fontsize=GA_LABEL)
    ax1.set_ylabel("Beta-cell PC 2", fontsize=GA_LABEL)
    ax1.set_title("1. More single-donor cells inflate FPR", fontsize=GA_TITLE, fontweight="bold", pad=34.0)

    ax1.text(
        0.04, 0.95,
        f"FPR: {fpr_s:.1f}% $\\rightarrow$ {fpr_l:.1f}%",
        transform=ax1.transAxes, ha="left", va="top", fontsize=GA_TICK, fontweight="bold", color=INK,
        zorder=8,
    )
    h_q1 = plt.Line2D([], [], color=INK, ls="--", lw=1.15, label="$q_{90}$ ($N=100$)")
    h_q6 = plt.Line2D([], [], color=C_FAIL, ls="-", lw=1.65, label="$q_{90}$ ($N=600$)")
    h_acc = plt.Line2D([], [], color="none", marker="o", ms=4.8, markerfacecolor="none", markeredgecolor=C_PASS, markeredgewidth=0.9, label="Accepted")
    h_fp = plt.Line2D([], [], color="none", marker="^", ms=5.2, markerfacecolor=C_FAIL, markeredgecolor=INK, markeredgewidth=0.4, label="False novel")
    ax1.legend(
        handles=[h_q1, h_q6, h_acc, h_fp],
        loc="lower center", bbox_to_anchor=(0.50, 1.01),
        ncol=2, fontsize=GA_TICK, frameon=False,
        handlelength=1.25, handletextpad=0.30, columnspacing=0.75, borderaxespad=0.0,
    )

    # ==================================================================
    # Panel 2 (Center): Local Effective Donor Support D_eff(x) Audit
    # ==================================================================
    gs_mid = outer[0, 1].subgridspec(1, 2, width_ratios=[1.0, 0.055], wspace=0.04)
    ax2 = fig.add_subplot(gs_mid[0, 0])
    bx, by = df_b["umap1"].to_numpy(), df_b["umap2"].to_numpy()
    b_de = df_b["d_eff_pca"].to_numpy()
    b_ct = df_b["cell_type"].to_numpy()
    norm_b = TwoSlopeNorm(vmin=1.0, vcenter=2.0, vmax=3.0)
    ord_de = np.argsort(-b_de)
    sc2 = ax2.scatter(
        bx[ord_de], by[ord_de], s=3.0, c=b_de[ord_de], cmap=CMAP_DEFF, norm=norm_b,
        alpha=0.90, linewidths=0, rasterized=True,
    )
    style_umap_frameless(ax2, bx, by, show_axes_L=True)

    m_ac = b_ct == "acinar"
    cx_ac, cy_ac = float(np.median(bx[m_ac])), float(np.median(by[m_ac]))
    ax2.text(
        cx_ac, cy_ac - 2.3, "Acinar",
        ha="center", va="top", fontsize=GA_TICK, fontweight="bold", color=INK,
        bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.86),
        zorder=7,
    )
    pct_low = float(np.mean(b_de < 2.0) * 100.0)
    ax2.set_title("2. Audit local support $D_{\\mathrm{eff}}(x)$", fontsize=GA_TITLE, fontweight="bold", pad=34.0)
    ax2.text(
        0.50, 1.05, f"Baron pancreas: {pct_low:.1f}% with $D_{{\\mathrm{{eff}}}} < 2$",
        transform=ax2.transAxes, ha="center", va="bottom", fontsize=GA_TICK, color=INK,
    )

    cax2 = fig.add_subplot(gs_mid[0, 1])
    cb2 = fig.colorbar(sc2, cax=cax2)
    style_colorbar(cb2, "$D_{\\mathrm{eff}}(x)$", ticks=[1.0, 2.0, 3.0], labelpad=3.0)
    cb2.ax.tick_params(labelsize=GA_TICK)
    cb2.set_label("$D_{\\mathrm{eff}}(x)$", fontsize=GA_LABEL, color=INK, labelpad=3.0)

    # ==================================================================
    # Panel 3 (Right): Nested LODO + Symmetric 4-Quadrant Triage
    # ==================================================================
    ax3 = fig.add_subplot(outer[0, 2])
    style_open_axes(ax3, grid_axis=None)
    ax3.tick_params(labelsize=GA_TICK)

    sub_p = df_plane[
        (df_plane["cohort"] == "Baron_Pancreas")
        & (df_plane["embedding"] == "Unintegrated_PCA")
        & (df_plane["test_donor"] == "human4")
    ]
    q_cell = float(sub_p["q_cell"].iloc[0])
    q_lodo = float(sub_p["q_lodo"].iloc[0])
    known = sub_p[sub_p["is_novel"] == 0]
    novel = sub_p[sub_p["is_novel"] == 1]

    ax3.scatter(known["d_eff"], known["anomaly_score"], s=11, c="#94A9BF", alpha=0.50, linewidths=0, rasterized=True, zorder=2)
    ax3.scatter(novel["d_eff"], novel["anomaly_score"], s=18, marker="^", c=C_NOVEL, edgecolors=INK, linewidths=0.35, alpha=0.88, rasterized=True, zorder=3)

    ax3.axvline(2.0, color=INK, ls="--", lw=1.05, zorder=4)
    ax3.axhline(q_cell, color=C_FAIL, ls=":", lw=1.35, zorder=4)
    ax3.axhline(q_lodo, color=C_PASS, ls="-", lw=1.60, zorder=4)

    halo = dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.88)
    ax3.text(1.04, 24.4, "Q4", ha="left", va="top", fontsize=GA_TICK, fontweight="bold", color=INK, bbox=halo, zorder=6)
    ax3.text(2.96, 24.4, "Q2", ha="right", va="top", fontsize=GA_TICK, fontweight="bold", color=INK, bbox=halo, zorder=6)
    ax3.text(1.04, 7.6, "Q3", ha="left", va="bottom", fontsize=GA_TICK, fontweight="bold", color=INK, bbox=halo, zorder=6)
    ax3.text(2.96, 7.6, "Q1", ha="right", va="bottom", fontsize=GA_TICK, fontweight="bold", color=INK, bbox=halo, zorder=6)

    ax3.set_xlim(0.95, 3.05)
    ax3.set_ylim(7.0, 25.0)
    ax3.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax3.set_xlabel("Local effective donor support $D_{\\mathrm{eff}}(x)$", fontsize=GA_LABEL)
    ax3.set_ylabel("30D $k$-NN anomaly score $s(x;\\mathcal{R})$", fontsize=GA_LABEL)
    ax3.set_title("3. Nested LODO and four-quadrant triage", fontsize=GA_TITLE, fontweight="bold", pad=34.0)

    h_kn = plt.Line2D([], [], color="none", marker="o", ms=4.5, markerfacecolor="#94A9BF", markeredgecolor="none", label="Known")
    h_nv = plt.Line2D([], [], color="none", marker="^", ms=5.0, markerfacecolor=C_NOVEL, markeredgecolor=INK, markeredgewidth=0.4, label="Unseen")
    h_lo = plt.Line2D([], [], color=C_PASS, ls="-", lw=1.60, label="LODO $q_{90}$")
    h_ce = plt.Line2D([], [], color=C_FAIL, ls=":", lw=1.35, label="Cell $q_{90}$")
    ax3.legend(
        handles=[h_kn, h_nv, h_lo, h_ce],
        loc="lower center", bbox_to_anchor=(0.50, 1.01),
        ncol=2, fontsize=GA_TICK, frameon=False,
        handlelength=1.25, handletextpad=0.30, columnspacing=0.80, borderaxespad=0.0,
    )

    for x_arr in (0.354, 0.676):
        fig.text(x_arr, 0.902, "$\\longrightarrow$", ha="center", va="center", fontsize=13.0, fontweight="bold", color=INK)

    fig.savefig(FIG_DIR / "GraphicalAbstract.pdf")
    sync_manuscript_copy(fig, FIG_DIR / "GraphicalAbstract.pdf", "GraphicalAbstract")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'GraphicalAbstract.pdf'}")


if __name__ == "__main__":
    main()
