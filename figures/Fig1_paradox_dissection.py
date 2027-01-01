"""Figure 1: Single-Donor Scaling Paradox and Causal Manifold-Contraction Mechanism.

Clean Elsevier CBC design (strict 8.0-10.5 pt unified typography, zero small-text clutter, identical axes):
  Top Row (a-c): Progressive 2D PCA contour filmstrip on Baron pancreatic beta cells (held-out human4),
                 with identical 0.75 pt frames across all three panels and clean unboxed FPR indicators.
  Bottom Row (d-e):
    d: 5-cohort D x N FPR phase heatmap rendered as clean pure-color tiles with generous inter-panel spacing
       and high-contrast colorbar (exact cell values in Supplementary Table S3).
    e: Two-arm causal dissection at D = 1 (Arm A: grow N_ref vs. Arm B: grow N_cal) with clean error bars
       and zero parenthetical text clutter.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIG_DIR))

from _cbc_style import (
    CBC_FULL_IN,
    FS_LABEL,
    FS_TICK,
    FS_TITLE,
    INK,
    OI_BLUE,
    OI_VERMILION,
    QUIET_GRAY,
    RESULTS_DIR,
    apply_cbc_style,
    panel_tag,
    style_colorbar,
    style_open_axes,
    sync_manuscript_copy,
)

CMAP_FPR = LinearSegmentedColormap.from_list(
    "cbc_fpr_div",
    ["#084594", "#4292C6", "#DCEAF5", "#F8F9FA", "#FDD49E", "#E6550D", "#8B1A1A"],
    N=256,
)


def _donor_mean(df: pd.DataFrame, group_cols: list[str], value_col: str) -> pd.DataFrame:
    per_d = df.groupby(group_cols + ["test_donor"], as_index=False)[value_col].mean()
    return per_d.groupby(group_cols, as_index=False)[value_col].mean()


def _style_boxed_frame(ax) -> None:
    """Uniform crisp 0.75 pt black frame across all three scatter panels (zero decorative highlight)."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.75)
    ax.tick_params(direction="in", length=2.8, width=0.70, labelsize=FS_TICK, color=INK, labelcolor=INK)


def main() -> None:
    apply_cbc_style()

    npz = np.load(RESULTS_DIR / "viz_baron_beta_contours.npz")
    df_scale = pd.read_csv(RESULTS_DIR / "paradox_scaling_and_detectors.csv")
    df_dis = pd.read_csv(RESULTS_DIR / "two_arm_dissection.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.05))
    outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.00, 1.08],
        hspace=0.46,
        left=0.088, right=0.985, top=0.878, bottom=0.095,
    )
    gs_top = outer[0].subgridspec(1, 3, wspace=0.14)
    gs_bot = outer[1].subgridspec(1, 2, width_ratios=[1.68, 1.0], wspace=0.44)

    # ==================================================================
    # Top Row (a-c): 3-Panel Progressive Real-Cell Filmstrip (Baron beta 2D PCA)
    # ==================================================================
    gx, gy = npz["gx"], npz["gy"]
    XX, YY = np.meshgrid(gx, gy)
    Z_d1_small = npz["Z_d1_small"]
    Z_d1_large = npz["Z_d1_large"]
    Z_d3_large = npz["Z_d3_large"]
    Z_te = npz["Z_te"]

    q_s, q_l, q_3 = float(npz["q90_d1_small"]), float(npz["q90_d1_large"]), float(npz["q90_d3_large"])
    fpr_s, fpr_l, fpr_3 = float(npz["fpr_d1_small"]), float(npz["fpr_d1_large"]), float(npz["fpr_d3_large"])
    fl_s = npz["flags_d1_small"].astype(bool)
    fl_l = npz["flags_d1_large"].astype(bool)
    fl_3 = npz["flags_d3_large"].astype(bool)

    xlim = (float(gx.min()) + 0.5, float(gx.max()) - 0.5)
    ylim = (float(gy.min()) - 1.2, float(gy.max()) + 0.8)

    ax_a = fig.add_subplot(gs_top[0, 0])
    _style_boxed_frame(ax_a)
    h_ref = ax_a.scatter(Z_d1_small[:, 0], Z_d1_small[:, 1], s=7, c=QUIET_GRAY, alpha=0.85, linewidths=0, rasterized=True, zorder=1)
    ax_a.contour(XX, YY, npz["field_d1_small"], levels=[q_s], colors=[INK], linestyles=["--"], linewidths=[1.25], zorder=3)
    h_acc = ax_a.scatter(Z_te[~fl_s, 0], Z_te[~fl_s, 1], s=10, facecolors="none", edgecolors=OI_BLUE, linewidths=0.65, alpha=0.78, zorder=4)
    h_fp = ax_a.scatter(Z_te[fl_s, 0], Z_te[fl_s, 1], s=15, marker="^", c=OI_VERMILION, edgecolors=INK, linewidths=0.35, alpha=0.95, zorder=5)
    ax_a.set_xlim(xlim); ax_a.set_ylim(ylim)
    ax_a.set_xlabel("Beta-cell PC 1")
    ax_a.set_ylabel("Beta-cell PC 2")
    ax_a.set_title("Single donor ($D = 1, N = 100$)", fontsize=FS_TITLE)
    ax_a.text(0.05, 0.05, f"FPR = {fpr_s:.1f}%", transform=ax_a.transAxes, ha="left", va="bottom", fontsize=FS_TICK, color=INK)
    panel_tag(ax_a, "a", dx=-0.05, dy=1.07)

    ax_b = fig.add_subplot(gs_top[0, 1])
    _style_boxed_frame(ax_b)
    ax_b.scatter(Z_d1_large[:, 0], Z_d1_large[:, 1], s=6, c=QUIET_GRAY, alpha=0.75, linewidths=0, rasterized=True, zorder=1)
    ax_b.contour(XX, YY, npz["field_d1_small"], levels=[q_s], colors=[INK], linestyles=["--"], linewidths=[1.00], zorder=3)
    ax_b.contour(XX, YY, npz["field_d1_large"], levels=[q_l], colors=[OI_VERMILION], linestyles=["-"], linewidths=[1.50], zorder=4)
    ax_b.scatter(Z_te[~fl_l, 0], Z_te[~fl_l, 1], s=10, facecolors="none", edgecolors=OI_BLUE, linewidths=0.65, alpha=0.78, zorder=5)
    ax_b.scatter(Z_te[fl_l, 0], Z_te[fl_l, 1], s=15, marker="^", c=OI_VERMILION, edgecolors=INK, linewidths=0.35, alpha=0.95, zorder=6)
    ax_b.set_xlim(xlim); ax_b.set_ylim(ylim)
    ax_b.set_yticklabels([])
    ax_b.set_xlabel("Beta-cell PC 1")
    ax_b.set_title("Same donor, $6\\times$ cells ($N = 600$)", fontsize=FS_TITLE)
    ax_b.text(0.05, 0.05, f"FPR = {fpr_l:.1f}%", transform=ax_b.transAxes, ha="left", va="bottom", fontsize=FS_TICK, color=INK)
    panel_tag(ax_b, "b", dx=-0.05, dy=1.07)

    ax_c = fig.add_subplot(gs_top[0, 2])
    _style_boxed_frame(ax_c)
    ax_c.scatter(Z_d3_large[:, 0], Z_d3_large[:, 1], s=6, c=QUIET_GRAY, alpha=0.75, linewidths=0, rasterized=True, zorder=1)
    ax_c.contour(XX, YY, npz["field_d3_large"], levels=[q_3], colors=[OI_BLUE], linestyles=["-"], linewidths=[1.50], zorder=4)
    ax_c.scatter(Z_te[~fl_3, 0], Z_te[~fl_3, 1], s=10, facecolors="none", edgecolors=OI_BLUE, linewidths=0.65, alpha=0.78, zorder=5)
    ax_c.scatter(Z_te[fl_3, 0], Z_te[fl_3, 1], s=15, marker="^", c=OI_VERMILION, edgecolors=INK, linewidths=0.35, alpha=0.95, zorder=6)
    ax_c.set_xlim(xlim); ax_c.set_ylim(ylim)
    ax_c.set_yticklabels([])
    ax_c.set_xlabel("Beta-cell PC 1")
    ax_c.set_title("3 donors, same budget ($D = 3$)", fontsize=FS_TITLE)
    ax_c.text(0.05, 0.05, f"FPR = {fpr_3:.1f}%", transform=ax_c.transAxes, ha="left", va="bottom", fontsize=FS_TICK, color=INK)
    panel_tag(ax_c, "c", dx=-0.05, dy=1.07)

    l_q100 = plt.Line2D([], [], color=INK, ls="--", lw=1.25)
    l_q600 = plt.Line2D([], [], color=OI_VERMILION, ls="-", lw=1.50)
    l_qd3 = plt.Line2D([], [], color=OI_BLUE, ls="-", lw=1.50)
    fig.legend(
        handles=[h_ref, h_acc, h_fp, l_q100, l_q600, l_qd3],
        labels=[
            "Reference cells", "Held-out known (accepted)", "Held-out known (false novel)",
            "$q_{90}$ ($D = 1, N = 100$)", "$q_{90}$ ($D = 1, N = 600$)", "$q_{90}$ ($D = 3, N = 600$)",
        ],
        loc="upper center", bbox_to_anchor=(0.535, 0.992),
        ncol=3, fontsize=FS_TICK, frameon=False, columnspacing=1.25, handlelength=1.45, labelspacing=0.30,
    )

    # ==================================================================
    # Panel d: 5-Cohort D x N FPR Phase Heatmap (Clean Pure-Color Tiles)
    # ==================================================================
    euc = df_scale[df_scale["detector"] == "euclidean_knn"]
    agg = _donor_mean(euc, ["cohort", "D_ref", "N_ref"], "fpr_known_to_novel_pct")

    gs_heat = gs_bot[0, 0].subgridspec(1, 6, width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 0.22], wspace=0.28)
    norm_fpr = TwoSlopeNorm(vmin=4.0, vcenter=10.0, vmax=46.0)

    row_labels = ["1", "3", "6", "12"]
    cohort_blocks = [
        ("Baron_Pancreas", "Baron", [1, 3], [200, 500, 1000], ["200", "500", "1k"]),
        ("HCA_Heart", "HCA", [1, 3, 6, 12], [150, 300, 450], ["150", "300", "450"]),
        ("Lee2020_Healthy_PBMC", "Lee Hlth.", [1, 3], [200, 500, 1000], ["200", "500", "1k"]),
        ("Lee2020_Mild_PBMC", "Lee Mild", [1, 3], [200, 500, 1000], ["200", "500", "1k"]),
        ("Kang_PBMC", "Kang", [1, 3, 6], [150, 300, 450], ["150", "300", "450"]),
    ]

    im_ref = None
    for b_i, (cname, btitle, d_avail, n_vals, x_labs) in enumerate(cohort_blocks):
        ax_h = fig.add_subplot(gs_heat[0, b_i])
        mat = np.full((4, 3), np.nan, dtype=float)
        d_to_row = {1: 0, 3: 1, 6: 2, 12: 3}
        sub = agg[agg["cohort"] == cname]
        for dv in d_avail:
            for c_i, nv in enumerate(n_vals):
                row_df = sub[(sub["D_ref"] == dv) & (sub["N_ref"] == nv)]
                if len(row_df) > 0:
                    mat[d_to_row[dv], c_i] = float(row_df["fpr_known_to_novel_pct"].iloc[0])

        cmap_use = CMAP_FPR.copy()
        cmap_use.set_bad(color="#F4F6F8")
        im_ref = ax_h.imshow(mat, cmap=cmap_use, norm=norm_fpr, aspect="auto")

        ax_h.set_xticks([0, 2])
        ax_h.set_xticklabels([x_labs[0], x_labs[2]], fontsize=FS_TICK)
        ax_h.tick_params(axis="x", length=2.5, width=0.65, pad=2.5)
        if b_i == 2:
            ax_h.set_xlabel("Reference cell budget $N_{\\mathrm{ref}}$", fontsize=FS_LABEL, labelpad=4.5)
        ax_h.set_yticks(np.arange(4))
        if b_i == 0:
            ax_h.set_yticklabels(row_labels, fontsize=FS_TICK)
            ax_h.set_ylabel("Reference donors $D$", fontsize=FS_LABEL)
            ax_h.tick_params(axis="y", length=2.8, width=0.70)
            panel_tag(ax_h, "d", dx=-0.85, dy=1.08)
        else:
            ax_h.set_yticklabels([])
            ax_h.tick_params(axis="y", left=False)
        ax_h.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax_h.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax_h.grid(which="minor", color="white", linestyle="-", linewidth=1.25)
        ax_h.tick_params(which="minor", length=0)
        for sp in ax_h.spines.values():
            sp.set_edgecolor("#C2CAD4")
            sp.set_linewidth(0.65)
        ax_h.set_title(btitle, fontsize=FS_TITLE, pad=5.5)

    cax = fig.add_subplot(gs_heat[0, 5])
    cb = fig.colorbar(im_ref, cax=cax)
    style_colorbar(cb, "FPR (%)", ticks=[5, 10, 20, 30, 45], labelpad=3.0)

    # ==================================================================
    # Panel e: Two-Arm Causal Dissection at D = 1 (Clean Bars, Zero Small Text)
    # ==================================================================
    ax_e = fig.add_subplot(gs_bot[0, 1])
    style_open_axes(ax_e, grid_axis="x")

    cohorts_dis = [
        ("Baron_Pancreas", "Baron"),
        ("HCA_Heart", "HCA heart"),
        ("Lee2020_Healthy_PBMC", "Lee Hlth."),
        ("Lee2020_Mild_PBMC", "Lee Mild"),
        ("Kang_PBMC", "Kang"),
    ]
    arm_a_m, arm_a_se, arm_b_m, arm_b_se = [], [], [], []
    for cname, _ in cohorts_dis:
        sc = df_dis[df_dis["cohort"] == cname]
        sa = sc[sc["arm"] == "ArmA_Geometry"].groupby(["test_donor", "n_ref"], as_index=False)["fpr_known_to_novel_pct"].mean()
        n_lo, n_hi = sa["n_ref"].min(), sa["n_ref"].max()
        pa = sa[sa["n_ref"].isin([n_lo, n_hi])].pivot(index="test_donor", columns="n_ref", values="fpr_known_to_novel_pct").dropna()
        da = pa[n_hi] - pa[n_lo]
        arm_a_m.append(float(da.mean()))
        arm_a_se.append(float(da.std(ddof=1) / np.sqrt(len(da))) if len(da) > 1 else 0.0)

        sb = sc[sc["arm"] == "ArmB_Calibration"].groupby(["test_donor", "n_cal"], as_index=False)["fpr_known_to_novel_pct"].mean()
        c_lo, c_hi = sb["n_cal"].min(), sb["n_cal"].max()
        pb = sb[sb["n_cal"].isin([c_lo, c_hi])].pivot(index="test_donor", columns="n_cal", values="fpr_known_to_novel_pct").dropna()
        db = pb[c_hi] - pb[c_lo]
        arm_b_m.append(float(db.mean()))
        arm_b_se.append(float(db.std(ddof=1) / np.sqrt(len(db))) if len(db) > 1 else 0.0)

    y = np.arange(len(cohorts_dis))[::-1]
    h = 0.36
    ax_e.axvline(0.0, color=INK, lw=0.85, zorder=2)
    ax_e.barh(
        y + h / 2, arm_a_m, height=h, xerr=arm_a_se,
        color=OI_VERMILION, edgecolor=INK, linewidth=0.55,
        error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=2.0),
        label="Arm A: grow $N_{\\mathrm{ref}}$", zorder=3,
    )
    ax_e.barh(
        y - h / 2, arm_b_m, height=h, xerr=arm_b_se,
        color=OI_BLUE, edgecolor=INK, linewidth=0.55,
        error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=2.0),
        label="Arm B: grow $N_{\\mathrm{cal}}$", zorder=3,
    )

    ax_e.set_yticks(y)
    ax_e.set_yticklabels([lbl for _, lbl in cohorts_dis], fontsize=FS_TICK)
    ax_e.set_xlim(-4.5, 24.5)
    ax_e.set_xticks([0, 5, 10, 15, 20])
    ax_e.set_xlabel("$\\Delta$FPR under $D = 1$ (pp)", fontsize=FS_LABEL)
    ax_e.set_title("Causal mechanism ($D = 1$)", fontsize=FS_TITLE, pad=5.5)
    ax_e.legend(loc="lower right", fontsize=FS_TICK, frameon=False, borderaxespad=0.20, handlelength=1.25)
    panel_tag(ax_e, "e", dx=-0.36, dy=1.08)

    fig.savefig(FIG_DIR / "Fig1_paradox_dissection.pdf")
    sync_manuscript_copy(fig, FIG_DIR / "Fig1_paradox_dissection.pdf", "Fig1_paradox_dissection")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'Fig1_paradox_dissection.pdf'}")


if __name__ == "__main__":
    main()
