"""Figure 4: Nested LODO Calibration Across 34 Donors, Severe COVID-19 Shift, and 7-8x Scaling Stability.

100% homogeneous two-row FPR% calibration architecture (zero mixed chart types, identical cohort
ordering across both rows, strict global semantic color lock: Terracotta = Cell LOO, Cool Gray =
Split-Cell 80/20, Deep Steel Blue = Nested LODO, Muted Teal = LODO QC-filtered):
  Top Row (a):    34-donor FPR at alpha = 10% across all five cohorts (mean +/- SE + per-donor dots)
                  paired on the right with Severe COVID-19 shift (unfiltered vs. QC-filtered LODO).
  Bottom Row (b): Full-width three-way refit-PCA 7-8x scaling stability across the exact same five
                  cohorts (bars = 7-8x grown FPR; open circles = 1x starting FPR).
  (Baron human4 four-quadrant plane appears in Graphical Abstract and Supplementary Fig. S1d;
   empirical donor margin D = 1..10 appears in Supplementary Fig. S3d.)
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIG_DIR))

from _cbc_style import (
    CBC_FULL_IN,
    C_FAIL,
    C_GRAY_MID,
    C_NOVEL,
    C_PASS,
    FS_LABEL,
    FS_TICK,
    FS_TITLE,
    INK,
    RESULTS_DIR,
    apply_cbc_style,
    panel_tag,
    style_open_axes,
    sync_manuscript_copy,
)


def main() -> None:
    apply_cbc_style()

    df_cal = pd.read_csv(RESULTS_DIR / "lodo_calibration_vs_cell_level.csv")
    df_dec = pd.read_csv(RESULTS_DIR / "deconfounding_stratified_checks.csv")
    df_stab = pd.read_csv(RESULTS_DIR / "scaling_stability_cell_vs_lodo.csv")
    df_plt = pd.read_csv(RESULTS_DIR / "covid_platelet_qc_audit.csv")

    fig = plt.figure(figsize=(CBC_FULL_IN, 6.20))
    outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.05, 1.00],
        hspace=0.46,
        left=0.088, right=0.985, top=0.865, bottom=0.100,
    )
    gs_top = outer[0].subgridspec(1, 2, width_ratios=[4.35, 1.55], wspace=0.26)

    # ==================================================================
    # Top Row (a): 34-Donor FPR Across 5 Cohorts + Severe COVID-19 Shift
    # ==================================================================
    ax_a1 = fig.add_subplot(gs_top[0, 0])
    ax_a2 = fig.add_subplot(gs_top[0, 1])
    style_open_axes(ax_a1, grid_axis="y")
    style_open_axes(ax_a2, grid_axis="y")

    cal10 = df_cal[df_cal["alpha_pct"] == 10]
    sev_df = df_dec[df_dec["check_name"] == "Lee2020_Healthy_to_Severe"]
    plt_clean_df = df_plt[
        (df_plt["analysis"] == "PlateletFiltered_Default_PCA")
        & (df_plt["group"].str.startswith("Severe_Clean_"))
    ]
    plt_clean_vals = plt_clean_df["flag_rate_pct"].to_numpy(dtype=float)

    cohorts_a = [
        ("Baron_Pancreas", "Baron\n($D = 4$)"),
        ("HCA_Heart_Nuclei", "HCA heart\n($D = 14$)"),
        ("Lee2020_Healthy_PBMC", "Lee Healthy\n($D = 4$)"),
        ("Lee2020_Mild_PBMC", "Lee Mild\n($D = 4$)"),
        ("Kang_PBMC", "Kang PBMC\n($D = 8$)"),
    ]
    x1 = np.arange(len(cohorts_a))
    w1 = 0.34
    l_nom = ax_a1.axhline(10.0, color=INK, ls="--", lw=0.85, zorder=1)

    a_handles = []
    for m_i, (col_cal, color, lbl) in enumerate([
        ("cell_fpr_pct", C_FAIL, "Cell LOO"),
        ("lodo_fpr_pct", C_PASS, "Nested LODO"),
    ]):
        means, ses = [], []
        for c_i, (cname, _) in enumerate(cohorts_a):
            sub_c = cal10[cal10["cohort"] == cname]
            vals = sub_c[col_cal].to_numpy(dtype=float)
            means.append(float(np.mean(vals)))
            ses.append(float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0)
            xpos = c_i + (m_i - 0.5) * w1
            offsets = np.linspace(-0.08, 0.08, vals.size) if vals.size > 1 else np.array([0.0])
            x_pts = np.empty_like(vals)
            x_pts[np.argsort(vals)] = xpos + offsets
            ax_a1.scatter(
                x_pts, vals, s=12.5, c="white", edgecolors=INK,
                linewidths=0.55, alpha=0.92, zorder=4.2,
            )

        bar_h = ax_a1.bar(
            x1 + (m_i - 0.5) * w1, means, width=w1, yerr=ses,
            color=color, edgecolor=INK, linewidth=0.55, alpha=0.90,
            error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=2.0),
            label=lbl, zorder=3,
        )
        a_handles.append(bar_h)

    ax_a1.set_xticks(x1)
    ax_a1.set_xticklabels([lbl for _, lbl in cohorts_a], fontsize=FS_TICK)
    ax_a1.set_xlim(-0.52, 4.52)
    ax_a1.set_ylim(0, 36.0)
    ax_a1.set_yticks([0, 10, 20, 30])
    ax_a1.set_ylabel("Known-cell / proxy FPR (%)", fontsize=FS_LABEL)
    ax_a1.set_title("Cross-donor calibration across all 34 donors ($\\alpha = 10\\%$)", fontsize=FS_TITLE, pad=7.0)
    panel_tag(ax_a1, "a", dx=-0.12, dy=1.08)

    hlth_lodo = float(cal10[cal10["cohort"] == "Lee2020_Healthy_PBMC"]["lodo_fpr_pct"].mean())
    ax_a2.axhline(hlth_lodo, color=INK, ls="--", lw=0.85, zorder=1.5)
    w2 = 0.28
    sev_series = [
        (sev_df["cell_flag_pct"].to_numpy(dtype=float), C_FAIL, None),
        (sev_df["lodo_flag_pct"].to_numpy(dtype=float), C_PASS, None),
        (plt_clean_vals, C_NOVEL, "LODO (QC-filtered)"),
    ]
    b_filt = None
    for s_i, (vals, color, lbl) in enumerate(sev_series):
        mv = float(np.mean(vals))
        sv = float(np.std(vals, ddof=1) / np.sqrt(vals.size))
        xpos = (s_i - 1) * w2
        bh = ax_a2.bar(
            [xpos], [mv], width=w2, yerr=[sv],
            color=color, edgecolor=INK, linewidth=0.55, alpha=0.90,
            error_kw=dict(ecolor=INK, elinewidth=0.75, capsize=1.8), zorder=3,
        )
        if lbl is not None:
            b_filt = bh
        offs = np.linspace(-0.055, 0.055, vals.size)
        x_pts = np.empty_like(vals)
        x_pts[np.argsort(vals)] = xpos + offs
        ax_a2.scatter(x_pts, vals, s=12.5, c="white", edgecolors=INK, linewidths=0.55, zorder=4.2)

    ax_a2.set_xticks([0.0])
    ax_a2.set_xticklabels(["Severe COVID\n($n = 4$)"], fontsize=FS_TICK)
    ax_a2.set_xlim(-0.54, 0.54)
    ax_a2.set_ylim(0, 102.0)
    ax_a2.set_yticks([0, 25, 50, 75, 100])
    ax_a2.set_ylabel("Flagged (%)", fontsize=FS_LABEL, labelpad=2.5)
    ax_a2.set_title("Disease shift", fontsize=FS_TITLE, pad=7.0)

    # Single unified frameless legend across top of figure for Row a
    fig.legend(
        handles=[a_handles[0], a_handles[1], b_filt, l_nom],
        labels=["Cell LOO", "Nested LODO", "LODO (QC-filtered)", "10% / Healthy baseline"],
        loc="upper center", bbox_to_anchor=(0.535, 0.980),
        ncol=4, fontsize=FS_TICK, frameon=False,
        columnspacing=1.20, handlelength=1.30, handletextpad=0.35,
    )

    # ==================================================================
    # Bottom Row (b): Full-Width Refit-PCA 7-8x Scaling Stability
    # ==================================================================
    ax_b = fig.add_subplot(outer[1, 0])
    style_open_axes(ax_b, grid_axis="y")
    ax_b.axhline(10.0, color=INK, ls="--", lw=0.85, zorder=1.5)

    stab_cohorts = [
        ("Baron_Pancreas", "Baron\n($D = 3$)"),
        ("HCA_Heart_Nuclei", "HCA heart\n($D = 10$)"),
        ("Lee2020_Healthy_PBMC", "Lee Healthy\n($D = 3$)"),
        ("Lee2020_Mild_PBMC", "Lee Mild\n($D = 3$)"),
        ("Kang_PBMC", "Kang PBMC\n($D = 6$)"),
    ]
    method_specs = [
        ("cell_fpr_pct", C_FAIL, "Cell LOO (7–8$\\times$)"),
        ("split_cell_fpr_pct", C_GRAY_MID, "Split-Cell 80/20 (7–8$\\times$)"),
        ("lodo_fpr_pct", C_PASS, "Nested LODO (7–8$\\times$)"),
    ]
    xb = np.arange(len(stab_cohorts), dtype=float)
    wb = 0.24

    for m_i, (col, col_c, lbl) in enumerate(method_specs):
        v_los, v_his = [], []
        for cname, _ in stab_cohorts:
            sub = df_stab[df_stab["cohort"] == cname]
            per_d = sub.groupby(["N_ref", "test_donor"], as_index=False)[col].mean()
            agg = per_d.groupby("N_ref", as_index=False)[col].mean().sort_values("N_ref")
            v_los.append(float(agg.iloc[0][col]))
            v_his.append(float(agg.iloc[-1][col]))

        xpos = xb + (m_i - 1) * wb
        ax_b.bar(xpos, v_his, width=wb, color=col_c, edgecolor=INK, linewidth=0.55, alpha=0.90, label=lbl, zorder=3)
        for xi, vlo, vhi in zip(xpos, v_los, v_his):
            if abs(vhi - vlo) > 0.5:
                ax_b.plot([xi, xi], [vlo, vhi], color=INK, lw=0.75, alpha=0.75, zorder=4)
            ax_b.scatter(xi, vlo, s=28, facecolors="white", edgecolors=INK, linewidths=0.85, zorder=5)

    h_b, l_b = ax_b.get_legend_handles_labels()
    h_b.append(plt.Line2D([], [], color="none", marker="o", ms=5.2, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.90))
    l_b.append("Open circle = $1\\times$ $N_{\\mathrm{ref}}$")

    ax_b.legend(
        handles=h_b, labels=l_b,
        loc="upper right", ncol=2, fontsize=FS_TICK, frameon=False,
        columnspacing=1.10, handlelength=1.25, handletextpad=0.32, labelspacing=0.28,
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in stab_cohorts], fontsize=FS_TICK)
    ax_b.set_xlim(-0.52, 4.55)
    ax_b.set_ylim(0, 26.5)
    ax_b.set_yticks([0, 5, 10, 15, 20, 25])
    ax_b.set_ylabel("Known-cell / proxy FPR (%)", fontsize=FS_LABEL)
    ax_b.set_title("Refit-PCA 7–8$\\times$ reference scaling stability at fixed $D$ ($\\alpha = 10\\%$)", fontsize=FS_TITLE, pad=7.0)
    panel_tag(ax_b, "b", dx=-0.085, dy=1.08)

    fig.savefig(FIG_DIR / "Fig4_lodo_calibration.pdf")
    sync_manuscript_copy(fig, FIG_DIR / "Fig4_lodo_calibration.pdf", "Fig4_lodo_calibration")
    plt.close(fig)
    print(f"[OK] Saved {FIG_DIR / 'Fig4_lodo_calibration.pdf'}")


if __name__ == "__main__":
    main()
