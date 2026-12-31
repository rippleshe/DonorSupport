"""Figure 1: The Single-Donor Scaling Paradox and Causal Manifold-Contraction Mechanism.

Design (zero spaghetti line charts; unified crimson=failure vs ocean-blue=calibrated semantics):
  Top Row (a-c): 3-panel progressive real-cell filmstrip on Baron pancreatic beta cells (unseen human4, 2D PCA),
                 showing D=1 N=100 -> D=1 N=600 (boundary shrinks inward, FPR quadruples) -> D=3 N=600 (calibrated).
  Bottom Row (d-e):
    d: 5-cohort (cleanly stratified 34-donor) D x N False-Positive Novelty Rate (FPR) Phase Heatmap:
       Baron pancreas (4 sep.) | HCA heart (14 sep.) | Lee Healthy PBMC (4 sep.) | Lee Mild PBMC (4 sep.) | Kang PBMC (1-lane).
    e: Two-Arm Causal Dissection at D=1 across all 5 cohorts (exact inverted_cdf conformal quantile),
       showing Arm A manifold contraction cleanly dominates Arm B across separately profiled cohorts.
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


def _style_boxed_frame(ax, highlight: bool = False) -> None:
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(INK if highlight else "#8E99A8")
        sp.set_linewidth(1.75 if highlight else 0.75)
    ax.tick_params(direction="in", length=2.5, width=0.65, labelsize=7.4, color=INK, labelcolor=INK)


def _corner_badge(ax, text: str, bold: bool = False) -> None:
    ax.text(
        0.04, 0.05, text, transform=ax.transAxes,
        ha="left", va="bottom", fontsize=7.2,
        fontweight="bold" if bold else "normal", color=INK,
        bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor=INK if bold else "#9AA3AF", linewidth=0.85 if bold else 0.55, alpha=0.95),
        zorder=8,
    )


def main() -> None:
    apply_cbc_style()

    npz = np.load(RESULTS_DIR / "viz_baron_beta_contours.npz")
    df_scale = pd.read_csv(RESULTS_DIR / "paradox_scaling_and_detectors.csv")
    df_dis = pd.read_csv(RESULTS_DIR / "two_arm_dissection.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 5.85))
    outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.00, 1.16],
        hspace=0.45,
        left=0.075, right=0.985, top=0.882, bottom=0.095,
    )
    gs_top = outer[0].subgridspec(1, 3, wspace=0.14)
    gs_bot = outer[1].subgridspec(1, 2, width_ratios=[1.96, 1.0], wspace=0.42)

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
    _style_boxed_frame(ax_a, highlight=False)
    h_ref = ax_a.scatter(Z_d1_small[:, 0], Z_d1_small[:, 1], s=7, c=QUIET_GRAY, alpha=0.85, linewidths=0, rasterized=True, zorder=1)
    ax_a.contour(XX, YY, npz["field_d1_small"], levels=[q_s], colors=[INK], linestyles=["--"], linewidths=[1.15], zorder=3)
    h_acc = ax_a.scatter(Z_te[~fl_s, 0], Z_te[~fl_s, 1], s=9, facecolors="none", edgecolors=OI_BLUE, linewidths=0.60, alpha=0.75, zorder=4)
    h_fp = ax_a.scatter(Z_te[fl_s, 0], Z_te[fl_s, 1], s=14, marker="^", c=OI_VERMILION, edgecolors=INK, linewidths=0.35, alpha=0.95, zorder=5)
    ax_a.set_xlim(xlim); ax_a.set_ylim(ylim)
    ax_a.set_xlabel("Beta-cell PC 1 (2D PCA)")
    ax_a.set_ylabel("Beta-cell PC 2")
    ax_a.set_title("Single donor ($D=1, N=100$)", fontsize=8.4, pad=5.0)
    _corner_badge(ax_a, f"FPR {fpr_s:.1f}%  |  $q_{{90}} = {q_s:.2f}$", bold=False)
    panel_tag(ax_a, "a", dx=-0.04, dy=1.06)

    ax_b = fig.add_subplot(gs_top[0, 1])
    _style_boxed_frame(ax_b, highlight=False)
    ax_b.scatter(Z_d1_large[:, 0], Z_d1_large[:, 1], s=6, c=QUIET_GRAY, alpha=0.75, linewidths=0, rasterized=True, zorder=1)
    ax_b.contour(XX, YY, npz["field_d1_small"], levels=[q_s], colors=[INK], linestyles=["--"], linewidths=[0.95], zorder=3)
    ax_b.contour(XX, YY, npz["field_d1_large"], levels=[q_l], colors=[OI_VERMILION], linestyles=["-"], linewidths=[1.45], zorder=4)
    ax_b.scatter(Z_te[~fl_l, 0], Z_te[~fl_l, 1], s=9, facecolors="none", edgecolors=OI_BLUE, linewidths=0.60, alpha=0.75, zorder=5)
    ax_b.scatter(Z_te[fl_l, 0], Z_te[fl_l, 1], s=14, marker="^", c=OI_VERMILION, edgecolors=INK, linewidths=0.35, alpha=0.95, zorder=6)
    ax_b.set_xlim(xlim); ax_b.set_ylim(ylim)
    ax_b.set_yticklabels([])
    ax_b.set_xlabel("Beta-cell PC 1 (2D PCA)")
    ax_b.set_title("Same donor, $6\\times$ cells ($N=600$)", fontsize=8.4, pad=5.0)
    _corner_badge(ax_b, f"FPR {fpr_l:.1f}%  |  $q_{{90}} = {q_l:.2f}$", bold=False)
    panel_tag(ax_b, "b", dx=-0.04, dy=1.06)

    ax_c = fig.add_subplot(gs_top[0, 2])
    _style_boxed_frame(ax_c, highlight=True)
    ax_c.scatter(Z_d3_large[:, 0], Z_d3_large[:, 1], s=6, c=QUIET_GRAY, alpha=0.75, linewidths=0, rasterized=True, zorder=1)
    ax_c.contour(XX, YY, npz["field_d3_large"], levels=[q_3], colors=[OI_BLUE], linestyles=["-"], linewidths=[1.50], zorder=4)
    ax_c.scatter(Z_te[~fl_3, 0], Z_te[~fl_3, 1], s=9, facecolors="none", edgecolors=OI_BLUE, linewidths=0.60, alpha=0.75, zorder=5)
    ax_c.scatter(Z_te[fl_3, 0], Z_te[fl_3, 1], s=14, marker="^", c=OI_VERMILION, edgecolors=INK, linewidths=0.35, alpha=0.95, zorder=6)
    ax_c.set_xlim(xlim); ax_c.set_ylim(ylim)
    ax_c.set_yticklabels([])
    ax_c.set_xlabel("Beta-cell PC 1 (2D PCA)")
    ax_c.set_title("3 donors, same budget ($D=3$)", fontsize=8.4, pad=5.0)
    _corner_badge(ax_c, f"FPR {fpr_3:.1f}%  |  $q_{{90}} = {q_3:.2f}$", bold=True)
    panel_tag(ax_c, "c", dx=-0.04, dy=1.06)

    l_q100 = plt.Line2D([], [], color=INK, ls="--", lw=1.15)
    l_q600 = plt.Line2D([], [], color=OI_VERMILION, ls="-", lw=1.45)
    l_qd3 = plt.Line2D([], [], color=OI_BLUE, ls="-", lw=1.50)
    fig.legend(
        handles=[h_ref, h_acc, h_fp, l_q100, l_q600, l_qd3],
        labels=[
            "Reference cells", "Held-out known (accepted)", "Held-out known (false novel)",
            "$q_{90}$ ($D=1, N=100$)", "$q_{90}$ ($D=1, N=600$)", "$q_{90}$ ($D=3, N=600$)",
        ],
        loc="upper center", bbox_to_anchor=(0.525, 0.992),
        ncol=3, fontsize=7.4, frameon=False, columnspacing=1.35, handlelength=1.45, labelspacing=0.28,
    )

    # ==================================================================
    # Panel d: 5-Cohort Cleanly Stratified D x N FPR Phase Heatmap
    # ==================================================================
    euc = df_scale[df_scale["detector"] == "euclidean_knn"]
    agg = _donor_mean(euc, ["cohort", "D_ref", "N_ref"], "fpr_known_to_novel_pct")

    gs_heat = gs_bot[0, 0].subgridspec(1, 6, width_ratios=[1.0, 1.0, 1.0, 1.0, 1.0, 0.16], wspace=0.25)
    norm_fpr = TwoSlopeNorm(vmin=4.0, vcenter=10.0, vmax=46.0)

    row_labels = ["$D=1$", "$D=3$", "$D=6$", "$D=12$"]
    cohort_blocks = [
        ("Baron_Pancreas", "Baron\n(4 sep.)", [1, 3], [200, 500, 1000], ["200", "500", "1k"]),
        ("HCA_Heart", "HCA heart\n(14 sep.)", [1, 3, 6, 12], [150, 300, 450], ["150", "300", "450"]),
        ("Lee2020_Healthy_PBMC", "Lee Healthy\n(4 sep.)", [1, 3], [200, 500, 1000], ["200", "500", "1k"]),
        ("Lee2020_Mild_PBMC", "Lee Mild\n(4 sep.)", [1, 3], [200, 500, 1000], ["200", "500", "1k"]),
        ("Kang_PBMC", "Kang PBMC\n(1 lane)", [1, 3, 6], [150, 300, 450], ["150", "300", "450"]),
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

        for r_i in range(4):
            for c_i in range(3):
                val = mat[r_i, c_i]
                if np.isnan(val):
                    continue
                is_dark = (val >= 28.0 or val <= 5.8)
                txt_col = "white" if is_dark else ("#111111" if r_i == 0 else "#2D3748")
                ax_h.text(
                    c_i, r_i, f"{val:.1f}",
                    ha="center", va="center", fontsize=5.85 if r_i > 0 else 6.0,
                    fontweight="bold" if r_i == 0 else "normal",
                    color=txt_col,
                )
        ax_h.set_xticks(np.arange(3))
        ax_h.set_xticklabels(x_labs, fontsize=6.1)
        ax_h.tick_params(axis="x", length=2.0, width=0.55, pad=2.0)
        if b_i == 2:
            ax_h.set_xlabel("Reference cell budget $N_{\\mathrm{ref}}$", fontsize=7.6, labelpad=4.0)
        ax_h.set_yticks(np.arange(4))
        if b_i == 0:
            ax_h.set_yticklabels(row_labels, fontsize=7.3)
            ax_h.set_ylabel("Reference donors", fontsize=8.0)
            ax_h.tick_params(axis="y", length=2.5, width=0.60)
            panel_tag(ax_h, "d", dx=-0.68, dy=1.10)
        else:
            ax_h.set_yticklabels([])
            ax_h.tick_params(axis="y", left=False)
        ax_h.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax_h.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax_h.grid(which="minor", color="white", linestyle="-", linewidth=1.15)
        ax_h.tick_params(which="minor", length=0)
        for sp in ax_h.spines.values():
            sp.set_edgecolor("#BCC5D0")
            sp.set_linewidth(0.60)
        ax_h.set_title(btitle, fontsize=6.9, pad=4.8)

    cax = fig.add_subplot(gs_heat[0, 5])
    cb = fig.colorbar(im_ref, cax=cax)
    style_colorbar(cb, "False-positive novelty rate (%)", ticks=[5, 10, 20, 30, 45], labelpad=1.8)

    # ==================================================================
    # Panel e: Two-Arm Causal Dissection at D=1 Across All 5 Clean Cohorts
    # ==================================================================
    ax_e = fig.add_subplot(gs_bot[0, 1])
    style_open_axes(ax_e, grid_axis="x")

    cohorts_dis = [
        ("Baron_Pancreas", "Baron"),
        ("HCA_Heart", "HCA heart"),
        ("Lee2020_Healthy_PBMC", "Lee Healthy"),
        ("Lee2020_Mild_PBMC", "Lee Mild"),
        ("Kang_PBMC", "Kang (1 lane)"),
    ]
    arm_a_m, arm_a_se, arm_b_m, arm_b_se, q_notes = [], [], [], [], []
    for cname, _ in cohorts_dis:
        sc = df_dis[df_dis["cohort"] == cname]
        sa = sc[sc["arm"] == "ArmA_Geometry"].groupby(["test_donor", "n_ref"], as_index=False)[["fpr_known_to_novel_pct", "q90"]].mean()
        n_lo, n_hi = sa["n_ref"].min(), sa["n_ref"].max()
        pa = sa[sa["n_ref"].isin([n_lo, n_hi])].pivot(index="test_donor", columns="n_ref", values="fpr_known_to_novel_pct").dropna()
        da = pa[n_hi] - pa[n_lo]
        qa_lo = float(sa[sa["n_ref"] == n_lo]["q90"].mean())
        qa_hi = float(sa[sa["n_ref"] == n_hi]["q90"].mean())
        arm_a_m.append(float(da.mean()))
        arm_a_se.append(float(da.std(ddof=1) / np.sqrt(len(da))) if len(da) > 1 else 0.0)
        q_notes.append(f"$q_{{90}}$: {qa_lo:.1f}$\\rightarrow${qa_hi:.1f}")

        sb = sc[sc["arm"] == "ArmB_Calibration"].groupby(["test_donor", "n_cal"], as_index=False)["fpr_known_to_novel_pct"].mean()
        c_lo, c_hi = sb["n_cal"].min(), sb["n_cal"].max()
        pb = sb[sb["n_cal"].isin([c_lo, c_hi])].pivot(index="test_donor", columns="n_cal", values="fpr_known_to_novel_pct").dropna()
        db = pb[c_hi] - pb[c_lo]
        arm_b_m.append(float(db.mean()))
        arm_b_se.append(float(db.std(ddof=1) / np.sqrt(len(db))) if len(db) > 1 else 0.0)

    y = np.arange(len(cohorts_dis))[::-1]
    h = 0.36
    ax_e.axvline(0.0, color=INK, lw=0.90, zorder=2)
    ax_e.barh(
        y + h / 2, arm_a_m, height=h, xerr=arm_a_se,
        color=OI_VERMILION, edgecolor=INK, linewidth=0.55,
        error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=1.8),
        label="Arm A: grow $N_{\\mathrm{ref}}$", zorder=3,
    )
    ax_e.barh(
        y - h / 2, arm_b_m, height=h, xerr=arm_b_se,
        color=OI_BLUE, edgecolor=INK, linewidth=0.55,
        error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=1.8),
        label="Arm B: grow $N_{\\mathrm{cal}}$", zorder=3,
    )
    for yi, ma, sea, mb, seb, qn in zip(y, arm_a_m, arm_a_se, arm_b_m, arm_b_se, q_notes):
        if ma >= 0:
            ax_e.text(ma + sea + 0.7, yi + h / 2, f"+{ma:.1f} ({qn})", va="center", ha="left", fontsize=5.8, color=INK)
        else:
            ax_e.text(ma - sea - 0.7, yi + h / 2, f"{ma:.1f}", va="center", ha="right", fontsize=5.9, color=INK)
        if mb >= 0:
            ax_e.text(mb + seb + 0.7, yi - h / 2, f"+{mb:.1f}", va="center", ha="left", fontsize=5.9, color=INK)
        else:
            ax_e.text(mb - seb - 0.7, yi - h / 2, f"{mb:.1f}", va="center", ha="right", fontsize=5.9, color=INK)

    ax_e.set_yticks(y)
    ax_e.set_yticklabels([lbl for _, lbl in cohorts_dis], fontsize=7.0)
    ax_e.set_xlim(-10.5, 49.0)
    ax_e.set_xticks([0, 10, 20, 30, 40])
    ax_e.set_xlabel("$\\Delta$FPR under $D = 1$ scaling (pp)")
    ax_e.set_title("Causal mechanism ($D = 1$)", fontsize=8.2)
    ax_e.legend(loc="lower right", fontsize=6.0, borderaxespad=0.15, handlelength=1.15)
    panel_tag(ax_e, "e", dx=-0.34, dy=1.10)

    out_pdf = FIG_DIR / "Fig1_paradox_dissection.pdf"
    sync_manuscript_copy(fig, out_pdf, "Fig1_paradox_dissection")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf}")


if __name__ == "__main__":
    main()
