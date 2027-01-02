"""Supplementary Figure S1: Theoretical Mechanism, Density-vs-Calibration Dissection, iLISI Concordance, and Four-Quadrant Plane.

Clean 2x2 Elsevier CBC layout (unified 8.0-10.5 pt pure-black Arial, global terracotta/steel-blue/teal
semantic color lock, zero callout boxes):
  a: Controlled low-D manifold-shift phase heatmap (Theorem 1: m=3 in R^30, Delta_donor/sigma_perp x N_ref).
  b: Two-arm density-vs-calibration dissection at D=1 across all five cohorts (Arm A: grow N_ref vs. Arm B: grow N_cal).
  c: Adaptive-median D_eff(x) vs. official harmonypy donor-iLISI (perplexity=30) concordance hexbin.
  d: Real four-quadrant decision plane on running example Baron human4 (nested 30D PCA LODO, Q1-Q4).
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm, TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIG_DIR))

from _cbc_style import (
    CBC_FULL_IN,
    CMAP_FPR,
    CMAP_HEX,
    C_FAIL,
    C_NOVEL,
    C_PASS,
    FS_LABEL,
    FS_TICK,
    FS_TITLE,
    INK,
    RESULTS_DIR,
    apply_cbc_style,
    panel_tag,
    style_colorbar,
    style_open_axes,
    sync_manuscript_copy,
)


def main() -> None:
    apply_cbc_style()

    df_sim = pd.read_csv(RESULTS_DIR / "manifold_shift_simulation.csv")
    df_dis = pd.read_csv(RESULTS_DIR / "two_arm_dissection.csv")
    df_scat = pd.read_csv(RESULTS_DIR / "viz_lisi_vs_deff_scatter.csv")
    df_plane = pd.read_csv(RESULTS_DIR / "viz_two_axis_decision_plane.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.95))
    outer = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.00, 1.04],
        width_ratios=[1.04, 1.00],
        hspace=0.56, wspace=0.38,
        left=0.105, right=0.965, top=0.935, bottom=0.072,
    )

    # ==================================================================
    # Panel a: Controlled Low-D Manifold-Shift Phase Heatmap (Theorem 1)
    # ==================================================================
    gs_a = outer[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.06], wspace=0.06)
    ax_a = fig.add_subplot(gs_a[0, 0])
    piv = df_sim.pivot_table(index="shift_ratio", columns="N_ref", values="fpr_pct", aggfunc="mean")
    ratios = piv.index.to_numpy(dtype=float)
    n_vals = piv.columns.to_numpy(dtype=int)
    mat_sim = piv.to_numpy(dtype=float)

    norm_fpr = TwoSlopeNorm(vmin=0.0, vcenter=10.0, vmax=100.0)
    im_a = ax_a.imshow(mat_sim, cmap=CMAP_FPR, norm=norm_fpr, aspect="auto")

    for r_i in range(mat_sim.shape[0]):
        for c_i in range(mat_sim.shape[1]):
            v = mat_sim[r_i, c_i]
            txt_c = "white" if v >= 58.0 else INK
            ax_a.text(
                c_i, r_i, f"{v:.0f}" if v >= 99.5 else f"{v:.1f}",
                ha="center", va="center", fontsize=FS_TICK,
                fontweight="bold" if (r_i == 0 or v >= 50.0) else "normal",
                color=txt_c,
            )

    ax_a.axhline(0.5, color=INK, ls="--", lw=0.95)
    ax_a.set_xticks(np.arange(len(n_vals)))
    ax_a.set_xticklabels([f"{n // 1000}k" if n >= 1000 else str(n) for n in n_vals], fontsize=FS_TICK)
    ax_a.set_yticks(np.arange(len(ratios)))
    ax_a.set_yticklabels([f"{r:.0f}$\\sigma_\\perp$" if r > 0 else "0 (null)" for r in ratios], fontsize=FS_TICK)
    ax_a.set_xticks(np.arange(-0.5, len(n_vals), 1), minor=True)
    ax_a.set_yticks(np.arange(-0.5, len(ratios), 1), minor=True)
    ax_a.grid(which="minor", color="white", ls="-", lw=0.95)
    ax_a.tick_params(which="minor", length=0)
    for sp in ax_a.spines.values():
        sp.set_edgecolor(INK)
        sp.set_linewidth(0.75)

    ax_a.set_xlabel("Single-donor $N_{\\mathrm{ref}}$", fontsize=FS_LABEL)
    ax_a.set_ylabel("Transverse shift $\\Delta_{\\mathrm{donor}}$", fontsize=FS_LABEL)
    ax_a.set_title("Controlled manifold shift ($m = 3$)", fontsize=FS_TITLE, pad=7.0)
    panel_tag(ax_a, "a", dx=-0.30, dy=1.06)

    cax_a = fig.add_subplot(gs_a[0, 1])
    cb_a = fig.colorbar(im_a, cax=cax_a)
    style_colorbar(cb_a, "FPR (%)", ticks=[0, 10, 50, 100], labelpad=2.5)

    # ==================================================================
    # Panel b: Two-Arm Density vs. Calibration Dissection at D = 1
    # ==================================================================
    ax_b = fig.add_subplot(outer[0, 1])
    style_open_axes(ax_b, grid_axis="x")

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

    y_b = np.arange(len(cohorts_dis))[::-1]
    h_b = 0.36
    ax_b.axvline(0.0, color=INK, lw=0.85, zorder=2)
    ax_b.barh(
        y_b + h_b / 2, arm_a_m, height=h_b, xerr=arm_a_se,
        color=C_FAIL, edgecolor=INK, linewidth=0.55,
        error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=2.0),
        label="Arm A: grow $N_{\\mathrm{ref}}$", zorder=3,
    )
    ax_b.barh(
        y_b - h_b / 2, arm_b_m, height=h_b, xerr=arm_b_se,
        color=C_PASS, edgecolor=INK, linewidth=0.55,
        error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=2.0),
        label="Arm B: grow $N_{\\mathrm{cal}}$", zorder=3,
    )

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for _, lbl in cohorts_dis], fontsize=FS_TICK)
    ax_b.set_xlim(-4.5, 24.5)
    ax_b.set_xticks([0, 5, 10, 15, 20])
    ax_b.set_xlabel("$\\Delta$FPR under $D = 1$ (pp)", fontsize=FS_LABEL)
    ax_b.set_title("Density vs. calibration dissection ($D = 1$)", fontsize=FS_TITLE, pad=7.0)
    ax_b.legend(loc="lower right", fontsize=FS_TICK, frameon=False, borderaxespad=0.20, handlelength=1.25)
    panel_tag(ax_b, "b", dx=-0.26, dy=1.06)

    # ==================================================================
    # Panel c: Adaptive-Median D_eff(x) vs. Official donor-iLISI Hexbin
    # ==================================================================
    gs_c = outer[1, 0].subgridspec(1, 2, width_ratios=[1.0, 0.06], wspace=0.06)
    ax_c = fig.add_subplot(gs_c[0, 0])
    style_open_axes(ax_c, grid_axis=None)

    x_lisi = df_scat["lisi30"].to_numpy(dtype=float)
    y_deff = df_scat["d_eff"].to_numpy(dtype=float)
    hb = ax_c.hexbin(
        x_lisi, y_deff, gridsize=34, cmap=CMAP_HEX,
        norm=LogNorm(vmin=1, vmax=350), mincnt=1, linewidths=0.15, edgecolors="none", zorder=2,
    )
    lim_hi = max(float(np.percentile(y_deff, 99.5)), float(np.percentile(x_lisi, 99.5))) + 0.35
    lim_hi = min(max(lim_hi, 6.2), 7.8)
    ax_c.plot([0.9, lim_hi], [0.9, lim_hi], color=INK, ls="--", lw=0.90, zorder=3)
    ax_c.axvline(2.0, color=C_FAIL, ls=":", lw=0.95, zorder=3)
    ax_c.axhline(2.0, color=C_FAIL, ls=":", lw=0.95, zorder=3)

    rho_pool = float(spearmanr(x_lisi, y_deff).statistic)
    agree_pool = float(np.mean((x_lisi < 2.0) == (y_deff < 2.0)) * 100.0)
    ax_c.text(
        0.97, 0.018,
        f"$\\rho = {rho_pool:.2f}$, $<2$ agree: {agree_pool:.1f}%",
        transform=ax_c.transAxes, ha="right", va="bottom", fontsize=FS_TICK, color=INK, zorder=5,
    )

    ax_c.set_xlim(0.85, lim_hi)
    ax_c.set_ylim(0.85, lim_hi)
    ax_c.set_xticks([1, 2, 3, 4, 5, 6])
    ax_c.set_yticks([1, 2, 3, 4, 5, 6])
    ax_c.set_xlabel("Official donor-iLISI (perp = 30)", fontsize=FS_LABEL)
    ax_c.set_ylabel("DonorSupport $D_{\\mathrm{eff}}(x)$", fontsize=FS_LABEL)
    ax_c.set_title("Concordance with donor-iLISI", fontsize=FS_TITLE, pad=36.0)
    panel_tag(ax_c, "c", dx=-0.30, dy=1.22)

    cax_c = fig.add_subplot(gs_c[0, 1])
    cb_c = fig.colorbar(hb, cax=cax_c, extend="max")
    style_colorbar(cb_c, "Cells", ticks=[1, 10, 100], labelpad=4.0)
    cb_c.ax.set_yticklabels(["1", "10", "100"])

    # ==================================================================
    # Panel d: Baron human4 Real Four-Quadrant Decision Plane (Q1-Q4)
    # ==================================================================
    ax_d = fig.add_subplot(outer[1, 1])
    style_open_axes(ax_d, grid_axis=None)

    sub_p = df_plane[
        (df_plane["cohort"] == "Baron_Pancreas")
        & (df_plane["embedding"] == "Unintegrated_PCA")
        & (df_plane["test_donor"] == "human4")
    ]
    q_cell = float(sub_p["q_cell"].iloc[0])
    q_lodo = float(sub_p["q_lodo"].iloc[0])
    known = sub_p[sub_p["is_novel"] == 0]
    novel = sub_p[sub_p["is_novel"] == 1]

    sc_kn = ax_d.scatter(
        known["d_eff"], known["anomaly_score"],
        s=9, c="#94A9BF", alpha=0.52, linewidths=0, rasterized=True,
        label="Held-out known", zorder=2,
    )
    sc_nv = ax_d.scatter(
        novel["d_eff"], novel["anomaly_score"],
        s=15, marker="^", c=C_NOVEL, edgecolors=INK, linewidths=0.30, alpha=0.86, rasterized=True,
        label="Unseen ductal", zorder=3,
    )

    l_sup = ax_d.axvline(2.0, color=INK, ls="--", lw=1.00, label="$D_{\\mathrm{eff}} = 2$", zorder=4)
    l_cel = ax_d.axhline(q_cell, color=C_FAIL, ls=":", lw=1.35, label="Cell $q_{90}$", zorder=4)
    l_lod = ax_d.axhline(q_lodo, color=C_PASS, ls="-", lw=1.45, label="LODO $q_{90}$", zorder=4)

    q_bg = dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.86)
    ax_d.text(1.04, 24.4, "Q4", ha="left", va="top", fontsize=FS_LABEL, fontweight="bold", color=INK, bbox=q_bg, zorder=5)
    ax_d.text(2.96, 24.4, "Q2", ha="right", va="top", fontsize=FS_LABEL, fontweight="bold", color=INK, bbox=q_bg, zorder=5)
    ax_d.text(1.04, 7.50, "Q3", ha="left", va="bottom", fontsize=FS_LABEL, fontweight="bold", color=INK, bbox=q_bg, zorder=5)
    ax_d.text(2.96, 7.50, "Q1", ha="right", va="bottom", fontsize=FS_LABEL, fontweight="bold", color=INK, bbox=q_bg, zorder=5)

    ax_d.set_xlim(0.95, 3.05)
    ax_d.set_ylim(7.0, 25.0)
    ax_d.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax_d.set_yticks([10, 15, 20, 25])
    ax_d.set_xlabel("Local effective donor support $D_{\\mathrm{eff}}(x)$", fontsize=FS_LABEL)
    ax_d.set_ylabel("30D $k$-NN anomaly score $s(x;\\mathcal{R})$", fontsize=FS_LABEL)
    ax_d.set_title("Four-quadrant triage (Baron human4)", fontsize=FS_TITLE, pad=36.0)
    ax_d.legend(
        handles=[sc_kn, sc_nv, l_lod, l_cel, l_sup],
        loc="lower center", bbox_to_anchor=(0.48, 1.015),
        ncol=3, fontsize=FS_TICK, frameon=False,
        columnspacing=0.60, handlelength=1.10, handletextpad=0.25, labelspacing=0.22,
    )
    panel_tag(ax_d, "d", dx=-0.24, dy=1.22)

    fig.savefig(FIG_DIR / "FigS1_targeted_verification.pdf")
    sync_manuscript_copy(fig, FIG_DIR / "FigS1_targeted_verification.pdf", "FigS1_targeted_verification")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'FigS1_targeted_verification.pdf'}")


if __name__ == "__main__":
    main()
